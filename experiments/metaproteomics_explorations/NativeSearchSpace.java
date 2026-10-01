import com.google.gson.stream.JsonWriter;
import edu.umich.andykong.msfragger.d;
import edu.umich.andykong.msfragger.g;
import edu.umich.andykong.msfragger.t;
import edu.umich.andykong.msfragger.x;
import java.io.BufferedWriter;
import java.io.OutputStreamWriter;
import java.io.InputStream;
import java.lang.invoke.MethodHandle;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.MethodType;
import java.lang.reflect.Constructor;
import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.attribute.BasicFileAttributes;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HexFormat;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;

/** Enumerate MSFragger 4.1's own candidate-only digestion and modified forms.
 * Run in Java source mode with the bound MSFragger JAR on the class path.
 * The obfuscated interfaces below are the installed engine's native phases:
 * FASTA decoding, all digest occurrences, deduplication, then modification expansion.
 * No digestion, mass-window, modification-cap, or decoy algorithm is reproduced here.
 */
public class NativeSearchSpace {
    private record Occurrence(String protein_id, int start0, int end0) {}

    private static Object field(Object object, String name) throws Exception {
        Field field = object.getClass().getDeclaredField(name);
        field.setAccessible(true);
        return field.get(object);
    }

    private static void field(Object object, String name, Object value) throws Exception {
        Field field = object.getClass().getDeclaredField(name);
        field.setAccessible(true);
        field.set(object, value);
    }

    private static Method method(Class<?> type, String name, Class<?>... parameters) throws Exception {
        Method method = type.getDeclaredMethod(name, parameters);
        method.setAccessible(true);
        return method;
    }

    private static String sequence(byte[] encoded, int start, int length) {
        byte[] decoded = new byte[length];
        for (int i = 0; i < length; i++) decoded[i] = t.a(encoded[start + i]);
        return new String(decoded, StandardCharsets.US_ASCII);
    }

    private static void identity(JsonWriter json, Path path, byte[] buffer) throws Exception {
        path = path.toRealPath();
        BasicFileAttributes before = Files.readAttributes(path, BasicFileAttributes.class);
        MessageDigest hash = MessageDigest.getInstance("SHA-256");
        try (InputStream stream = Files.newInputStream(path)) {
            for (int count; (count = stream.read(buffer)) >= 0;) hash.update(buffer, 0, count);
        }
        BasicFileAttributes after = Files.readAttributes(path, BasicFileAttributes.class);
        if (before.size() != after.size() || !before.lastModifiedTime().equals(after.lastModifiedTime())
                || !before.fileKey().equals(after.fileKey())) {
            throw new IllegalStateException("Native digest definition input changed while hashing: " + path);
        }
        json.beginObject();
        json.name("path").value(path.toString());
        json.name("size").value(before.size());
        json.name("mtime_ns").value(before.lastModifiedTime().to(TimeUnit.NANOSECONDS));
        json.name("sha256").value(HexFormat.of().formatHex(hash.digest()));
        json.endObject();
    }

    private static void exportDigestDefinition(String parameters, Path output) throws Exception {
        output = output.toAbsolutePath();
        if (Files.exists(output)) throw new IllegalArgumentException("Refuse to overwrite native digest definition");
        String sourceFile = System.getProperty("jdk.launcher.sourcefile");
        if (sourceFile == null) throw new IllegalStateException("Digest export requires Java source-file mode");
        Path engine = Path.of(x.class.getProtectionDomain().getCodeSource().getLocation().toURI());
        x config = new x(parameters, false);
        float[] masses = (float[]) field(config, "am");
        float[] fixed = (float[]) field(config, "af");
        byte[] buffer = new byte[65536];
        Path partial = Files.createTempFile(output.getParent(), ".native-digest-", ".partial");
        try {
            try (JsonWriter json = new JsonWriter(Files.newBufferedWriter(partial, StandardCharsets.UTF_8))) {
                json.beginObject();
                json.name("status").value("complete");
                json.name("residue_masses").beginObject();
                for (char residue = 'A'; residue <= 'Z'; residue++) {
                    float mass = masses[residue - 'A'];
                    System.out.println("NATIVE_RESIDUE\t" + residue + "\t" + (double) mass + "\t" + (double) fixed[residue]);
                    if (!Float.isFinite(mass) || mass < 0.0f || (mass == 0.0f && fixed[residue] != 0.0f)) {
                        throw new IllegalStateException("Unsupported native zero-base or nonphysical residue: " + residue);
                    }
                    if (mass != 0.0f) json.name(Character.toString(residue)).value((double) mass);
                }
                json.endObject();
                json.name("mass_lower").value((double) field(config, "g"));
                json.name("mass_upper").value((double) field(config, "h"));
                json.name("arithmetic").value("sequential_float64_sum_of_native_float32_residue_masses");
                json.name("lower_inclusive").value(false);
                json.name("upper_inclusive").value(true);
                json.name("includes_fixed_modifications").value(false);
                json.name("includes_water").value(false);
                json.name("includes_variable_modifications").value(false);
                json.name("origin").beginObject();
                json.name("engine"); identity(json, engine, buffer);
                json.name("parameters"); identity(json, Path.of(parameters), buffer);
                json.name("producer"); identity(json, Path.of(sourceFile), buffer);
                json.endObject();
                json.endObject();
            }
            Files.move(partial, output, StandardCopyOption.ATOMIC_MOVE);
        } finally {
            Files.deleteIfExists(partial);
        }
    }

    public static void main(String[] args) throws Throwable {
        if (args.length == 3 && args[0].equals("--digest-definition")) {
            exportDigestDefinition(args[1], Path.of(args[2]));
            return;
        }
        if (args.length != 2) throw new IllegalArgumentException("Usage: NativeSearchSpace.java PARAMS OUTPUT_JSONL");
        Path output = Path.of(args[1]).toAbsolutePath();
        if (Files.exists(output)) throw new IllegalArgumentException("Refuse to overwrite native search-space output");
        x config = new x(args[0], false);
        t index = new t(config);
        ExecutorService workers = Executors.newFixedThreadPool(config.b);
        Path partial = Files.createTempFile(output.getParent(), ".native-search-space-", ".partial");
        try {
            index.a = new g(config);
            String original = index.a.e;
            // This adapter is for candidate-only XK-encoded entries, never the reference database.
            // The encoding keeps every original parent coordinate two residues downstream.
            for (int start = 1; start < original.length();) {
                int end = original.indexOf('[', start);
                if (end < 0 || !original.startsWith("XK", start)) {
                    throw new IllegalArgumentException("Native candidate audit requires XK on every target and decoy entry");
                }
                start = end + 1;
            }
            byte[] encoded = (byte[]) method(t.class, "b", ExecutorService.class).invoke(index, workers);
            Class<?> digestClass = Class.forName("edu.umich.andykong.msfragger.s");
            Constructor<?> constructor = digestClass.getDeclaredConstructor(x.class, g.class, byte[].class);
            constructor.setAccessible(true);
            Object digest = constructor.newInstance(config, index.a, encoded);
            method(digestClass, "a", ExecutorService.class).invoke(digest, workers);
            int[] starts = (int[]) field(digest, "b");
            byte[] lengths = (byte[]) field(digest, "c");
            Map<String, List<Occurrence>> occurrences = new HashMap<>();
            long occurrenceCount = 0;
            for (int i = 0; i < starts.length; i++) {
                int start = starts[i], length = Byte.toUnsignedInt(lengths[i]);
                if (encoded[start] < 65) throw new IllegalStateException("Artificial candidate acquired protein N-terminal status");
                int entryStart = original.lastIndexOf('[', start - 1) + 1;
                int relative = start - entryStart;
                String peptide = sequence(encoded, start, length);
                if (relative < 2 || peptide.indexOf('X') >= 0) {
                    throw new IllegalStateException("Native digestion produced an artificial boundary peptide");
                }
                String proteinId = index.a.a(start).split("\\s+", 2)[0];
                occurrences.computeIfAbsent(peptide, ignored -> new ArrayList<>())
                    .add(new Occurrence(proteinId, relative, relative + length));
                occurrenceCount++;
            }
            // Capture all physical occurrences before the engine discards duplicate peptide rows.
            method(digestClass, "a", ExecutorService.class, boolean.class).invoke(digest, workers, true);
            Class<?> formsClass = Class.forName("edu.umich.andykong.msfragger.u");
            Constructor<?> formsConstructor = formsClass.getDeclaredConstructor();
            formsConstructor.setAccessible(true);
            Object forms = formsConstructor.newInstance();
            field(forms, "a", config);
            field(forms, "b", digest);
            method(formsClass, "a").invoke(forms);
            method(formsClass, "a", ExecutorService.class).invoke(forms, workers);
            method(formsClass, "b").invoke(forms);
            starts = (int[]) field(forms, "c");
            int[] packed = (int[]) field(forms, "d");
            float[] masses = (float[]) field(forms, "e");
            Method decoder = method(formsClass, "b", int.class, int.class, byte[].class, int.class);
            MethodHandle decode = MethodHandles.lookup().unreflect(decoder).asType(
                MethodType.methodType(float[].class, Object.class, int.class, int.class, byte[].class, int.class));
            long rows = 0;
            try (BufferedWriter writer = Files.newBufferedWriter(partial, StandardCharsets.UTF_8);
                 JsonWriter json = new JsonWriter(writer)) {
                json.setLenient(true); // JSONL contains consecutive top-level objects.
                for (int i = 0; i < starts.length; i++) {
                    int start = starts[i], length = Byte.toUnsignedInt(d.a(packed[i]));
                    String peptide = sequence(encoded, start, length);
                    float[] modifications = (float[]) decode.invokeExact(forms, start, length, encoded, d.b(packed[i]));
                    List<Occurrence> owners = occurrences.get(peptide);
                    if (owners == null) throw new IllegalStateException("Native form has no original digest occurrence");
                    json.beginObject();
                    json.name("sequence").value(peptide);
                    json.name("oxidation_sites").beginArray();
                    for (int site = 0; site < modifications.length; site++) {
                        float delta = modifications[site];
                        if (delta == 0.0f) continue;
                        if (peptide.charAt(site) != 'M' || Float.floatToIntBits(delta) != Float.floatToIntBits(15.9949f)) {
                            throw new IllegalStateException("Native candidate form has unsupported or artificial-terminal modification: " + peptide + " site=" + (site + 1) + " delta=" + delta);
                        }
                        json.value(site + 1);
                    }
                    json.endArray();
                    json.name("acetyl").value(false);
                    json.name("neutral_mass").value((double) (masses[i] + config.ak + config.al));
                    json.name("occurrences").beginArray();
                    for (Occurrence owner : owners) {
                        json.beginObject();
                        json.name("protein_id").value(owner.protein_id());
                        json.name("start0").value(owner.start0());
                        json.name("end0").value(owner.end0());
                        json.endObject();
                    }
                    json.endArray();
                    json.endObject();
                    writer.newLine();
                    rows += owners.size();
                }
            }
            Files.move(partial, output, StandardCopyOption.ATOMIC_MOVE);
            JsonWriter summary = new JsonWriter(new OutputStreamWriter(System.out, StandardCharsets.UTF_8));
            summary.beginObject();
            summary.name("native_digest_occurrences").value(occurrenceCount);
            summary.name("native_unique_forms").value(starts.length);
            summary.name("output_form_occurrences").value(rows);
            summary.name("native_digest_residue_mass_lower").value((double) field(config, "g"));
            summary.name("native_digest_residue_mass_upper").value((double) field(config, "h"));
            summary.name("native_nterm_mass").value((double) config.ak);
            summary.name("native_cterm_mass").value((double) config.al);
            summary.endObject();
            summary.flush();
            System.out.println();
        } finally {
            workers.shutdownNow();
            Files.deleteIfExists(partial);
        }
    }
}
