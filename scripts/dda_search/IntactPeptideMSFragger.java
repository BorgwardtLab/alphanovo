import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import com.google.gson.stream.JsonReader;
import com.google.gson.stream.JsonToken;
import com.google.gson.stream.JsonWriter;
import edu.umich.andykong.msfragger.MSFragger;
import edu.umich.andykong.msfragger.d;
import edu.umich.andykong.msfragger.g;
import edu.umich.andykong.msfragger.t;
import edu.umich.andykong.msfragger.v;
import edu.umich.andykong.msfragger.x;
import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.IOException;
import java.io.StringReader;
import java.lang.reflect.Constructor;
import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/** Search native reference products together with intact AlphaNovo peptide entries.
 * This adapter uses MSFragger's native API. The native engine owns reference
 * digestion, deduplication, modification expansion, cache serialization and scoring.
 * Only AlphaNovo digest occurrences are replaced before those remaining phases.
 */
public final class IntactPeptideMSFragger {
    private static final String BOUNDARY = "XK";
    private static final int AUDIT_BYTES_PER_OCCURRENCE = 512;
    private static final int MAX_FORM_SEQUENCE_LENGTH = Byte.toUnsignedInt((byte) -1);
    private static final int MAX_REQUEST_LINE_LENGTH = 4096;
    private static final Gson JSON = new GsonBuilder().disableHtmlEscaping().setPrettyPrinting().create();

    private record Parents(int[] starts, int[] ends) {}
    private record Counts(int native_occurrences, int reference_occurrences,
                          int retained_parents, int eligible_parents, int unique_forms) {}
    private record Built(t index, Object forms, Counts counts,
                         Map<String, List<Occurrence>> occurrences) {}
    private record Prepared(Path cache, Path manifest, Map<String, Object> proof) {}
    private record Occurrence(String protein_id, int start0, int end0, boolean protein_nterm) {}
    private record Chemistry(List<Integer> oxidationSites, boolean acetyl) {}
    private record FormKey(String sequence, boolean acetyl, List<Integer> oxidationSites) {}
    private record RequestFilter(String path, Set<FormKey> forms) {}
    private record ExportOptions(boolean nativeOnly, Path requests) {}
    private record FormArrays(int[] starts, int[] packed, float[] masses, byte[] encoded,
                              Method modifications) {}
    private record Exported(long forms, long occurrences) {}

    private static final class FormOutput implements AutoCloseable {
        private final BufferedWriter writer;
        private JsonWriter json;

        private FormOutput(Path path) throws IOException {
            writer = Files.newBufferedWriter(path, StandardCharsets.UTF_8);
        }

        private JsonWriter json() {
            if (json == null) {
                json = new JsonWriter(writer);
                json.setLenient(true);
            }
            return json;
        }

        private void newLine() throws IOException {
            writer.newLine();
        }

        @Override
        public void close() throws IOException {
            // Empty JSONL has no JSON document for Gson to finish.
            if (json == null) writer.close();
            else json.close();
        }
    }

    private static Field member(Class<?> type, String name) throws Exception {
        Field result = type.getDeclaredField(name);
        result.setAccessible(true);
        return result;
    }

    private static Object field(Object object, String name) throws Exception {
        return member(object.getClass(), name).get(object);
    }

    private static void field(Object object, String name, Object value) throws Exception {
        member(object.getClass(), name).set(object, value);
    }

    private static Method method(Class<?> type, String name, Class<?>... parameters) throws Exception {
        Method result = type.getDeclaredMethod(name, parameters);
        result.setAccessible(true);
        return result;
    }


    private static Path location(Class<?> type) throws Exception {
        return Path.of(type.getProtectionDomain().getCodeSource().getLocation().toURI()).toRealPath();
    }


    private static Map<String, String> parameters(Path path) throws Exception {
        Map<String, String> result = new LinkedHashMap<>();
        for (String original : Files.readAllLines(path, StandardCharsets.UTF_8)) {
            String line = original.split("#", 2)[0].trim();
            if (line.isEmpty()) continue;
            int equals = line.indexOf('=');
            if (equals <= 0) throw new IllegalArgumentException("Invalid MSFragger parameter line: " + line);
            String key = line.substring(0, equals).trim();
            if (result.put(key, line.substring(equals + 1).trim()) != null) {
                throw new IllegalArgumentException("Repeated MSFragger parameter: " + key);
            }
        }
        return result;
    }

    private static void required(Map<String, String> parameters, String key, String expected) {
        if (!expected.equals(parameters.get(key))) {
            throw new IllegalArgumentException("Intact peptide adapter requires " + key + " = " + expected);
        }
    }

    private static void validateParameters(Map<String, String> parameters) {
        required(parameters, "calibrate_mass", "0");
        required(parameters, "data_type", "0");
        required(parameters, "num_enzyme_termini", "2");
        required(parameters, "search_enzyme_name_1", "stricttrypsin");
        required(parameters, "search_enzyme_cut_1", "KR");
        required(parameters, "search_enzyme_nocut_1", "");
        required(parameters, "search_enzyme_sense_1", "C");
        required(parameters, "search_enzyme_name_2", "null");
        required(parameters, "labile_search_mode", "off");
        if (Double.parseDouble(parameters.get("add_X_user_amino_acid")) != 0.0
                || Double.parseDouble(parameters.get("add_Cterm_protein")) != 0.0) {
            throw new IllegalArgumentException("Artificial boundaries require inert X and no protein C-terminal modification");
        }
        for (Map.Entry<String, String> entry : parameters.entrySet()) {
            if (entry.getKey().startsWith("variable_mod_") && entry.getValue().contains("]")) {
                throw new IllegalArgumentException("Protein C-terminal modifications are unsupported for intact additions");
            }
        }
    }

    private static boolean candidate(String header) {
        return header.startsWith("a|alphanovo") || header.startsWith("rev_a|alphanovo");
    }

    private static Parents parents(g database) throws Exception {
        List<?> entries = (List<?>) field(database, "i");
        if (entries.isEmpty()) throw new IllegalArgumentException("The search FASTA has no searchable records");
        Class<?> type = entries.get(0).getClass();
        Field header = member(type, "a"), start = member(type, "b"), length = member(type, "c");
        int count = 0;
        for (Object entry : entries) if (candidate((String) header.get(entry))) count++;
        int[] starts = new int[count], ends = new int[count];
        int index = 0;
        for (Object entry : entries) {
            String name = (String) header.get(entry);
            if (!candidate(name)) continue;
            int offset = start.getInt(entry), size = length.getInt(entry);
            if (size <= BOUNDARY.length() || !database.e.startsWith(BOUNDARY, offset)) {
                throw new IllegalArgumentException("AlphaNovo target and decoy entries require XK: " + name);
            }
            if (index > 0 && offset <= ends[index - 1]) {
                throw new IllegalStateException("Native AlphaNovo entries overlap or are unordered");
            }
            starts[index] = offset;
            ends[index++] = Math.addExact(offset, size);
        }
        return new Parents(starts, ends);
    }

    private static boolean candidateOccurrence(int start, Parents parents) {
        int position = Arrays.binarySearch(parents.starts(), start);
        if (position < 0) position = -position - 2;
        return position >= 0 && start < parents.ends()[position];
    }

    private static double parentMass(g database, Parents parents, int parent, float[] masses) {
        double mass = 0.0;
        for (int position = parents.starts()[parent] + BOUNDARY.length(); position < parents.ends()[parent]; position++) {
            char residue = database.e.charAt(position);
            if (residue < 'A' || residue > 'Z' || !Float.isFinite(masses[residue - 'A'])
                    || masses[residue - 'A'] <= 0.0f) {
                throw new IllegalArgumentException("Unsupported residue in intact AlphaNovo entry "
                                                   + database.a(position) + ": " + residue);
            }
            mass += masses[residue - 'A'];
        }
        return mass;
    }

    private static int referenceOccurrences(Object digest, Parents parents) throws Exception {
        int[] starts = (int[]) field(digest, "b");
        byte[] lengths = (byte[]) field(digest, "c");
        float[] masses = (float[]) field(digest, "d");
        boolean[] flags = (boolean[]) field(digest, "e");
        boolean[][] sites = (boolean[][]) field(digest, "f");
        int kept = 0;
        for (int position = 0; position < starts.length; position++) {
            if (candidateOccurrence(starts[position], parents)) continue;
            starts[kept] = starts[position];
            lengths[kept] = lengths[position];
            masses[kept] = masses[position];
            if (flags != null) flags[kept] = flags[position];
            if (sites != null) sites[kept] = sites[position];
            kept++;
        }
        return kept;
    }

    private static void resizeOccurrences(Object digest, int size) throws Exception {
        field(digest, "b", Arrays.copyOf((int[]) field(digest, "b"), size));
        field(digest, "c", Arrays.copyOf((byte[]) field(digest, "c"), size));
        field(digest, "d", Arrays.copyOf((float[]) field(digest, "d"), size));
        boolean[] flags = (boolean[]) field(digest, "e");
        boolean[][] sites = (boolean[][]) field(digest, "f");
        if (flags != null) field(digest, "e", Arrays.copyOf(flags, size));
        if (sites != null) field(digest, "f", Arrays.copyOf(sites, size));
    }

    private static int appendParents(Object digest, x config, g database, byte[] encoded,
                                     Parents parents, int referenceCount) throws Exception {
        float[] residueMasses = (float[]) field(config, "am");
        int minimum = (int) field(config, "e"), maximum = (int) field(config, "f");
        double lower = (double) field(config, "g"), upper = (double) field(config, "h");
        Method append = method(digest.getClass(), "a", v.class, int.class, int.class, double.class, x.class);
        v additions = new v();
        int eligible = 0;
        for (int parent = 0; parent < parents.starts().length; parent++) {
            int start = parents.starts()[parent] + BOUNDARY.length(), end = parents.ends()[parent];
            double mass = parentMass(database, parents, parent, residueMasses);
            if (end - start < minimum || end - start > maximum || mass <= lower || mass > upper) continue;
            if (encoded[start] < 'A') throw new IllegalStateException("AlphaNovo parent has artificial protein N-terminal status");
            append.invoke(digest, additions, start, end - 1, mass, config);
            eligible++;
        }
        resizeOccurrences(digest, Math.addExact(referenceCount, eligible));
        method(digest.getClass(), "a", v.class, int.class).invoke(digest, additions, referenceCount);
        additions.b();
        return eligible;
    }

    private static String occurrenceKey(byte[] encoded, int start, int length) {
        byte[] key = Arrays.copyOfRange(encoded, start, start + length);
        for (int position = 0; position < key.length; position++) {
            if (t.a(key[position]) == 'I') key[position] += 'L' - 'I';
        }
        return new String(key, StandardCharsets.US_ASCII);
    }

    private static Map<String, List<Occurrence>> captureOccurrences(Object digest, g database,
                                                                   byte[] encoded) throws Exception {
        int[] starts = (int[]) field(digest, "b");
        byte[] lengths = (byte[]) field(digest, "c");
        long limit = Runtime.getRuntime().maxMemory() / 4 / AUDIT_BYTES_PER_OCCURRENCE;
        if (starts.length > limit) {
            throw new IllegalArgumentException("Native form audit needs a larger heap or smaller FASTA; occurrences="
                                               + starts.length + ", owner budget=" + limit);
        }
        Map<String, List<Occurrence>> result = new HashMap<>();
        for (int position = 0; position < starts.length; position++) {
            int start = starts[position], length = Byte.toUnsignedInt(lengths[position]);
            int entryStart = database.e.lastIndexOf('[', start - 1) + 1;
            int clippedOffset = database.f.charAt(entryStart) < 'A' ? 1 : 0;
            String protein = database.a(start).split("\\s+", 2)[0];
            Occurrence occurrence = new Occurrence(protein, start - entryStart + clippedOffset,
                                                   start - entryStart + clippedOffset + length, encoded[start] < 'A');
            result.computeIfAbsent(occurrenceKey(encoded, start, length), ignored -> new ArrayList<>()).add(occurrence);
        }
        return result;
    }

    private static Object expandForms(Object digest, x config, ExecutorService workers) throws Exception {
        method(digest.getClass(), "a", ExecutorService.class, boolean.class).invoke(digest, workers, true);
        Class<?> type = Class.forName("edu.umich.andykong.msfragger.u");
        Constructor<?> constructor = type.getDeclaredConstructor();
        constructor.setAccessible(true);
        Object forms = constructor.newInstance();
        field(forms, "a", config);
        field(forms, "b", digest);
        method(type, "a").invoke(forms);
        method(type, "a", ExecutorService.class).invoke(forms, workers);
        method(type, "b").invoke(forms);
        return forms;
    }

    private static void assignIndex(t index, Object forms, byte[] encoded) throws Exception {
        field(index, "b", forms);
        field(index, "c", encoded);
        for (String[] pair : new String[][]{{"d", "c"}, {"e", "d"}, {"f", "e"}, {"g", "f"}, {"h", "g"}}) {
            field(index, pair[0], field(forms, pair[1]));
        }
        field(forms, "b", null);
    }

    private static Built build(x config, boolean sourceSpecific, boolean audit, ExecutorService workers) throws Exception {
        t index = new t(config);
        index.a = new g(config);
        Parents parents = parents(index.a);
        byte[] encoded = (byte[]) method(t.class, "b", ExecutorService.class).invoke(index, workers);
        Class<?> type = Class.forName("edu.umich.andykong.msfragger.s");
        Constructor<?> constructor = type.getDeclaredConstructor(x.class, g.class, byte[].class);
        constructor.setAccessible(true);
        Object digest = constructor.newInstance(config, index.a, encoded);
        method(type, "a", ExecutorService.class).invoke(digest, workers);
        int nativeCount = ((int[]) field(digest, "b")).length;
        int referenceCount = 0, eligible = 0;
        for (int start : (int[]) field(digest, "b")) {
            if (!candidateOccurrence(start, parents)) referenceCount++;
        }
        if (sourceSpecific) {
            referenceCount = referenceOccurrences(digest, parents);
            eligible = appendParents(digest, config, index.a, encoded, parents, referenceCount);
        }
        Map<String, List<Occurrence>> owners = audit ? captureOccurrences(digest, index.a, encoded) : null;
        Object forms = expandForms(digest, config, workers);
        assignIndex(index, forms, encoded);
        Counts counts = new Counts(nativeCount, referenceCount, parents.starts().length,
                                   eligible, ((int[]) field(forms, "c")).length);
        return new Built(index, forms, counts, owners);
    }

    private static List<Path> caches(Path directory) throws Exception {
        try (var paths = Files.list(directory)) {
            return paths.filter(path -> path.getFileName().toString().endsWith(".pepindex")).sorted().toList();
        }
    }

    private static void writeManifest(Path destination, Map<String, Object> value, boolean replace) throws Exception {
        Path partial = Files.createTempFile(destination.getParent(), ".intact-index-", ".partial");
        try {
            Files.writeString(partial, JSON.toJson(value) + "\n", StandardCharsets.UTF_8);
            if (replace) Files.move(partial, destination, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
            else {
                if (Files.exists(destination)) throw new IllegalArgumentException("Refuse to overwrite index proof: " + destination);
                Files.move(partial, destination, StandardCopyOption.ATOMIC_MOVE);
            }
        } finally {
            Files.deleteIfExists(partial);
        }
    }

    private static Counts writeNative(x config, ExecutorService workers) throws Exception {
        Built built = build(config, true, false, workers);
        method(t.class, "a").invoke(built.index());
        return built.counts();
    }

    private static void readNative(x config, Counts counts, ExecutorService workers) throws Exception {
        t loaded = new t(config);
        loaded.a(workers);
        if (((int[]) field(loaded, "d")).length != counts.unique_forms()) {
            throw new IllegalStateException("Native index readback changed the form census");
        }
    }

    private static Prepared prepare(Path parameters, String engine) throws Exception {
        Map<String, String> settings = parameters(parameters);
        validateParameters(settings);
        Path database = Path.of(settings.get("database_name")).toRealPath();
        if (!caches(database.getParent()).isEmpty()) {
            throw new IllegalArgumentException("Intact index preparation requires an exclusive directory without existing peptide indexes");
        }
        x config = new x(parameters.toString(), false);
        ExecutorService workers = Executors.newFixedThreadPool(config.b);
        Path cache;
        Counts counts;
        try {
            Counts built = writeNative(config, workers);
            List<Path> written = caches(database.getParent());
            if (written.size() != 1) throw new IllegalStateException("Native writer did not publish exactly one prepared peptide index");
            cache = written.get(0).toRealPath();
            System.gc();
            readNative(config, built, workers);
            if (!caches(database.getParent()).equals(List.of(cache))) {
                throw new IllegalStateException("Native index reader regenerated the prepared index");
            }
            counts = built;
        } finally {
            workers.shutdownNow();
        }
        Path manifest = cache.resolveSibling(cache.getFileName() + ".json");
        Map<String, Object> proof = new LinkedHashMap<>();
        proof.put("status", "prepared");
        proof.put("policy", "native_reference_digestion_and_intact_alphanovo_additions");
        proof.put("engine", engine);
        proof.put("adapter", location(IntactPeptideMSFragger.class).toString());
        proof.put("parameters", parameters.toRealPath().toString());
        proof.put("database", database.toString());
        proof.put("cache", cache.toString());
        proof.put("counts", counts);
        proof.put("engine_index_reused", false);
        writeManifest(manifest, proof, false);
        System.out.println("INTACT_INDEX_PREPARED\t" + cache + "\t" + counts.unique_forms());
        return new Prepared(cache, manifest, proof);
    }

    private static String sequence(byte[] encoded, int start, int length) {
        byte[] decoded = new byte[length];
        for (int position = 0; position < length; position++) decoded[position] = t.a(encoded[start + position]);
        return new String(decoded, StandardCharsets.US_ASCII);
    }

    private static Chemistry chemistry(String sequence, float[] modifications) {
        float oxidation = 15.9949f, acetylMass = 42.0106f;
        boolean acetyl = false;
        List<Integer> sites = new ArrayList<>();
        for (int position = 0; position < modifications.length; position++) {
            float delta = modifications[position];
            if (delta == 0.0f) continue;
            if (sequence.charAt(position) == 'M' && Float.floatToIntBits(delta) == Float.floatToIntBits(oxidation)) {
                sites.add(position + 1);
            } else if (position == 0 && Float.floatToIntBits(delta) == Float.floatToIntBits(acetylMass)) {
                acetyl = true;
            } else if (position == 0 && sequence.charAt(position) == 'M'
                    && Float.floatToIntBits(delta) == Float.floatToIntBits(oxidation + acetylMass)) {
                sites.add(position + 1);
                acetyl = true;
            } else {
                throw new IllegalArgumentException("Native form audit supports only methionine oxidation and protein N-terminal acetylation");
            }
        }
        return new Chemistry(sites, acetyl);
    }

    private static String requestLine(BufferedReader input) throws Exception {
        StringBuilder line = new StringBuilder();
        for (int value; (value = input.read()) >= 0;) {
            if (value == '\n') return line.toString();
            if (line.length() == MAX_REQUEST_LINE_LENGTH) {
                throw new IllegalArgumentException("Native form request line exceeds the parser bound");
            }
            line.append((char) value);
        }
        return line.isEmpty() ? null : line.toString();
    }

    private static FormKey requestForm(String line) throws Exception {
        try (JsonReader input = new JsonReader(new StringReader(line))) {
            input.setLenient(false);
            input.beginArray();
            if (input.peek() != JsonToken.STRING) throw new IllegalArgumentException("Request sequence must be a string");
            String peptide = input.nextString();
            if (peptide.length() > MAX_FORM_SEQUENCE_LENGTH || !peptide.matches("[A-HJ-Z]+")) {
                throw new IllegalArgumentException("Request sequence must be bounded uppercase I/L-canonical residues");
            }
            if (input.peek() != JsonToken.BOOLEAN) throw new IllegalArgumentException("Request acetyl flag must be boolean");
            boolean acetyl = input.nextBoolean();
            List<Integer> sites = new ArrayList<>();
            input.beginArray();
            int previous = 0;
            while (input.hasNext()) {
                if (input.peek() != JsonToken.NUMBER) throw new IllegalArgumentException("Oxidation site must be an integer");
                String number = input.nextString();
                if (number.length() > 3 || !number.matches("[1-9][0-9]*")) {
                    throw new IllegalArgumentException("Oxidation site must be a bounded positive integer");
                }
                int site = Integer.parseInt(number);
                if (site <= previous || site > peptide.length() || peptide.charAt(site - 1) != 'M') {
                    throw new IllegalArgumentException("Oxidation sites must be sorted distinct methionine positions");
                }
                sites.add(site);
                previous = site;
            }
            input.endArray();
            input.endArray();
            if (input.peek() != JsonToken.END_DOCUMENT) throw new IllegalArgumentException("Trailing request content");
            return new FormKey(peptide, acetyl, List.copyOf(sites));
        }
    }

    private static RequestFilter requestFilter(Path path) throws Exception {
        long budget = Runtime.getRuntime().maxMemory() / 8;
        if (Files.size(path) > budget) throw new IllegalArgumentException("Native form request file exceeds the heap budget");
        Set<FormKey> forms = new HashSet<>();
        long estimatedBytes = 0, lineNumber = 0;
        try (BufferedReader input = Files.newBufferedReader(path, StandardCharsets.UTF_8)) {
            for (String line; (line = requestLine(input)) != null;) {
                lineNumber++;
                FormKey form;
                try {
                    form = requestForm(line);
                } catch (Exception error) {
                    throw new IllegalArgumentException("Malformed native form request " + path + ":" + lineNumber, error);
                }
                if (!forms.add(form)) throw new IllegalArgumentException("Repeated native form request " + path + ":" + lineNumber);
                estimatedBytes = Math.addExact(estimatedBytes, 192L + form.sequence().length() * 2L
                                               + form.oxidationSites().size() * 32L);
                if (estimatedBytes > budget) throw new IllegalArgumentException("Native form requests exceed the heap budget");
            }
        }
        return new RequestFilter(path.toRealPath().toString(), forms);
    }

    private static FormArrays formArrays(Built built) throws Exception {
        int[] starts = (int[]) field(built.forms(), "c"), packed = (int[]) field(built.forms(), "d");
        float[] masses = (float[]) field(built.forms(), "e");
        if (starts.length != built.counts().unique_forms() || packed.length != starts.length || masses.length != starts.length) {
            throw new IllegalStateException("Native form arrays disagree with the complete form census");
        }
        return new FormArrays(starts, packed, masses, (byte[]) field(built.index(), "c"),
            method(built.forms().getClass(), "b", int.class, int.class, byte[].class, int.class));
    }

    private static long writeForm(FormOutput destination, Built built, x config, FormArrays arrays,
                                  RequestFilter filter, int position) throws Exception {
        int start = arrays.starts()[position], length = Byte.toUnsignedInt(d.a(arrays.packed()[position]));
        String peptide = sequence(arrays.encoded(), start, length);
        float[] modifications = (float[]) arrays.modifications()
            .invoke(built.forms(), start, length, arrays.encoded(), d.b(arrays.packed()[position]));
        Chemistry chemistry = chemistry(peptide, modifications);
        if (filter != null && !filter.forms().contains(new FormKey(peptide.replace('I', 'L'),
                                                                  chemistry.acetyl(), chemistry.oxidationSites()))) return 0;
        List<Occurrence> owners = built.occurrences().get(occurrenceKey(arrays.encoded(), start, length));
        if (owners == null || owners.isEmpty()) throw new IllegalStateException("Native form lost all digest occurrences");
        JsonWriter output = destination.json();
        output.beginObject();
        output.name("sequence").value(peptide);
        output.name("oxidation_sites").beginArray();
        for (int site : chemistry.oxidationSites()) output.value(site);
        output.endArray();
        output.name("acetyl").value(chemistry.acetyl());
        output.name("neutral_mass").value((double) (arrays.masses()[position] + config.ak + config.al));
        output.name("occurrences").beginArray();
        int written = 0;
        for (Occurrence owner : owners) {
            if (chemistry.acetyl() && !owner.protein_nterm()) continue;
            output.beginObject();
            output.name("protein_id").value(owner.protein_id());
            output.name("start0").value(owner.start0());
            output.name("end0").value(owner.end0());
            output.name("protein_nterm").value(owner.protein_nterm());
            output.endObject();
            written++;
        }
        if (written == 0) throw new IllegalStateException("Protein-terminal chemistry has no eligible source occurrence");
        output.endArray();
        output.endObject();
        return written;
    }

    private static Exported writeForms(Path partial, Built built, x config, RequestFilter filter) throws Exception {
        FormArrays arrays = formArrays(built);
        long forms = 0, occurrences = 0;
        try (FormOutput output = new FormOutput(partial)) {
            for (int position = 0; position < built.counts().unique_forms(); position++) {
                long written = writeForm(output, built, config, arrays, filter, position);
                if (written == 0) continue;
                output.newLine();
                forms++;
                occurrences = Math.addExact(occurrences, written);
            }
        }
        if (filter == null && forms != built.counts().unique_forms()) {
            throw new IllegalStateException("Unfiltered native form export changed the complete form census");
        }
        return new Exported(forms, occurrences);
    }

    private static void exportForms(Path parameters, Path output, ExportOptions options) throws Exception {
        validateParameters(parameters(parameters));
        if (Files.exists(output)) throw new IllegalArgumentException("Refuse to overwrite native form audit: " + output);
        Path audit = output.resolveSibling(output.getFileName() + ".audit.json");
        if (options.requests() != null && Files.exists(audit)) throw new IllegalArgumentException("Refuse to overwrite filtered form audit: " + audit);
        RequestFilter filter = options.requests() == null ? null : requestFilter(options.requests());
        x config = new x(parameters.toString(), false);
        ExecutorService workers = Executors.newFixedThreadPool(config.b);
        Path partial = Files.createTempFile(output.getParent(), ".intact-forms-", ".partial");
        try {
            Built built = build(config, !options.nativeOnly(), true, workers);
            Exported exported = writeForms(partial, built, config, filter);
            Files.move(partial, output, StandardCopyOption.ATOMIC_MOVE);
            if (filter != null) {
                Map<String, Object> proof = new LinkedHashMap<>();
                proof.put("status", "complete");
                proof.put("counts", built.counts());
                proof.put("requested_forms", filter.forms().size());
                proof.put("exported_forms", exported.forms());
                proof.put("exported_occurrences", exported.occurrences());
                proof.put("requests", filter.path());
                proof.put("parameters", parameters.toRealPath().toString());
                proof.put("output", output.toRealPath().toString());
                writeManifest(audit, proof, false);
            }
            System.out.println("INTACT_FORMS_EXPORTED\t" + output + "\t" + JSON.toJson(built.counts()));
        } finally {
            workers.shutdownNow();
            Files.deleteIfExists(partial);
        }
    }

    private static ExportOptions exportOptions(String[] args) {
        boolean nativeOnly = false;
        Path requests = null;
        for (int position = 3; position < args.length; position++) {
            if (args[position].equals("--native") && !nativeOnly) nativeOnly = true;
            else if (args[position].equals("--partial") && position + 1 < args.length) {
                if (Integer.parseInt(args[++position]) < 0) throw new IllegalArgumentException("Partial index must be nonnegative");
            } else if (requests == null && position == 3 && !args[position].startsWith("--")) {
                requests = Path.of(args[position]).toAbsolutePath();
            } else throw new IllegalArgumentException("Unknown native form audit option: " + args[position]);
        }
        return new ExportOptions(nativeOnly, requests);
    }

    private static void validateSearchArgs(String[] args) {
        for (int position = 1; position < args.length; position++) {
            if (!args[position].startsWith("--")) continue;
            if (!args[position].equals("--partial") || position != args.length - 2
                    || Integer.parseInt(args[position + 1]) < 0) {
                throw new IllegalArgumentException("Unsupported intact-peptide search option: " + args[position]);
            }
            position++;
        }
    }

    private static boolean passThrough(String[] args) {
        if (args.length == 0 || args[0].equals("--generate_expect_functions")) return true;
        return Arrays.stream(args).anyMatch(argument -> List.of("--help", "--version", "--config", "--print-paths")
            .contains(argument));
    }

    private static String archiveLink(String source, Path destination) throws Exception {
        Files.createLink(destination, Path.of(source));
        return destination.toString();
    }

    private static void archive(Prepared prepared, String[] args) throws Exception {
        String configured = System.getenv("ALPHANOVO_INTACT_PROOF_ROOT");
        if (configured == null) return;
        if (configured.isBlank()) throw new IllegalArgumentException("ALPHANOVO_INTACT_PROOF_ROOT must name a directory");
        Path root = Path.of(configured).toAbsolutePath();
        Files.createDirectories(root);
        String name = "search";
        if (args.length > 2 && args[args.length - 2].equals("--partial")) name = "part-" + args[args.length - 1];
        Path directory = Files.createDirectory(root.toRealPath().resolve(name));
        Map<String, Object> archived = new LinkedHashMap<>(prepared.proof());
        for (String artifact : List.of("parameters", "database", "cache")) {
            String original = (String) prepared.proof().get(artifact);
            Path link = directory.resolve(Path.of(original).getFileName());
            if (!artifact.equals("cache")) archived.put("source_" + artifact, original);
            archived.put(artifact, archiveLink(original, link));
        }
        String cache = (String) archived.get("cache");
        Path manifest = Path.of(cache + ".json");
        writeManifest(manifest, archived, false);
        System.out.println("INTACT_INDEX_ARCHIVED\t" + manifest);
    }

    private static void completeSearch(Prepared prepared, String[] args) throws Exception {
        if (!caches(prepared.cache().getParent()).equals(List.of(prepared.cache()))) {
            throw new IllegalStateException("MSFragger did not retain its prepared intact peptide index");
        }
        prepared.proof().put("status", "complete");
        prepared.proof().put("engine_index_reused", true);
        writeManifest(prepared.manifest(), prepared.proof(), true);
        archive(prepared, args);
        System.out.println("INTACT_INDEX_REUSED\t" + prepared.cache());
    }

    private static void verifyAssignments(String[] args) throws Exception {
        if ("1".equals(System.getenv("ALPHANOVO_DDA_SEARCH_PHASE_ONLY"))) return;
        boolean partial = args.length > 2 && args[args.length - 2].equals("--partial");
        if (partial && "1".equals(System.getenv("ALPHANOVO_INTACT_MERGE_PENDING"))) return;
        String python = System.getenv("ALPHANOVO_DDA_PYTHON");
        if (python == null || python.isBlank()) {
            throw new IllegalArgumentException("Intact searches require ALPHANOVO_DDA_PYTHON for pre-rescoring ownership validation");
        }
        Path parameters = Path.of(args[0]).toAbsolutePath();
        List<String> command = new ArrayList<>(List.of(python, "-m", "scripts.dda_search.protein_assignments",
            "--parameters", parameters.toString(), "--adapter", location(IntactPeptideMSFragger.class).toString(),
            "--java-home", System.getProperty("java.home"), "--workdir", parameters.getParent().toString()));
        int end = partial ? args.length - 2 : args.length;
        for (int position = 1; position < end; position++) {
            command.add("--raw");
            command.add(args[position]);
        }
        int status = new ProcessBuilder(command).inheritIO().start().waitFor();
        if (status != 0) throw new IllegalStateException("Native source ownership validation failed: " + status);
    }

    public static void main(String[] args) throws Throwable {
        String engine = location(x.class).toString();
        if (passThrough(args)) {
            MSFragger.main(args);
            return;
        }
        if (args[0].equals("--prepare-index")) {
            if (args.length != 2) throw new IllegalArgumentException("Usage: --prepare-index PARAMS");
            prepare(Path.of(args[1]).toAbsolutePath(), engine);
            return;
        }
        if (args[0].equals("--export-forms")) {
            if (args.length < 3) throw new IllegalArgumentException("Usage: --export-forms PARAMS OUTPUT_JSONL [REQUEST_JSONL] [--native] [--partial N]");
            exportForms(Path.of(args[1]).toAbsolutePath(), Path.of(args[2]).toAbsolutePath(), exportOptions(args));
            return;
        }
        if (args[0].startsWith("--") || !Files.isRegularFile(Path.of(args[0]))) {
            throw new IllegalArgumentException("An intact peptide search requires an explicit MSFragger parameter file");
        }
        validateSearchArgs(args);
        Prepared prepared = prepare(Path.of(args[0]).toAbsolutePath(), engine);
        System.gc();
        MSFragger.main(args);
        completeSearch(prepared, args);
        verifyAssignments(args);
    }
}
