#ifndef _GNU_SOURCE
#define _GNU_SOURCE 1
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <mutex>
#include <pthread.h>
#include <sched.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <thread>
#include <tuple>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {
using Mass = int64_t;
using Clock = std::chrono::steady_clock;

[[noreturn]] void fail(const std::string& message) { throw std::runtime_error(message); }

Mass integer(std::string_view text, const std::string& label) {
    Mass value = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    if (text.empty() || parsed.ec != std::errc() || parsed.ptr != text.data() + text.size())
        fail("Invalid integer for " + label + ": " + std::string(text));
    return value;
}

Mass add_mass(Mass a, Mass b) {
    if (a < 0 || b < 0 || a > std::numeric_limits<Mass>::max() - b)
        fail("Mass integer overflow or negative mass");
    return a + b;
}

std::vector<std::string_view> split(std::string_view text, char delimiter) {
    std::vector<std::string_view> fields;
    size_t start = 0;
    while (true) {
        const size_t end = text.find(delimiter, start);
        fields.push_back(text.substr(start, end == text.npos ? end : end - start));
        if (end == text.npos) break;
        start = end + 1;
    }
    return fields;
}

bool whitespace(char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; }

std::string json_string(const std::string& value) {
    std::ostringstream out;
    out << '"';
    for (unsigned char c : value) {
        if (c == '"' || c == '\\') out << '\\' << c;
        else if (c < 32) out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << int(c) << std::dec;
        else out << c;
    }
    out << '"';
    return out.str();
}

struct Options {
    std::string queries, profile, reference, kind, output;
    size_t threads = 0, shards = 0;
    double fraction = 1.0;
};

Options options(int argc, char** argv) {
    Options out;
    std::vector<std::string> seen;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (key == "--help") {
            std::cout << "--queries PATH --mass-profile PATH --reference PATH "
                         "--reference-kind uniref100|uhgp90 --output DIRECTORY "
                         "--threads N --shards N [--sample-fraction F]\n";
            std::exit(0);
        }
        if (std::find(seen.begin(), seen.end(), key) != seen.end()) fail("Duplicate option: " + key);
        seen.push_back(key);
        if (i + 1 >= argc) fail("Missing value for " + key);
        const std::string value = argv[++i];
        if (key == "--queries") out.queries = value;
        else if (key == "--mass-profile") out.profile = value;
        else if (key == "--reference") out.reference = value;
        else if (key == "--reference-kind") out.kind = value;
        else if (key == "--output") out.output = value;
        else if (key == "--threads" || key == "--shards") {
            const Mass n = integer(value, key);
            if (n <= 0 || static_cast<uint64_t>(n) > std::numeric_limits<size_t>::max()) fail(key + " must be a positive size");
            (key == "--threads" ? out.threads : out.shards) = static_cast<size_t>(n);
        } else if (key == "--sample-fraction") {
            size_t used = 0;
            out.fraction = std::stod(value, &used);
            if (used != value.size() || !std::isfinite(out.fraction) || out.fraction <= 0 || out.fraction > 1)
                fail("--sample-fraction must be in (0,1]");
        } else fail("Unknown option: " + key);
    }
    if (out.queries.empty() || out.profile.empty() || out.reference.empty() || out.output.empty() ||
        !out.threads || !out.shards || (out.kind != "uniref100" && out.kind != "uhgp90"))
        fail("Missing required option or invalid --reference-kind; use --help");
    return out;
}

struct Profile {
    std::array<Mass, 256> aa{};
    Mass scale = 0, tolerance = 0, water = 0, oxidation = 0, acetylation = 0;
    int max_mods = -1;
};

Profile load_profile(const std::string& path) {
    std::ifstream input(path);
    if (!input) fail("Cannot open mass profile: " + path);
    Profile p;
    std::vector<std::string> seen;
    std::string line;
    const std::string alphabet = "ACDEFGHIKMNPQRSTVWY";
    while (std::getline(input, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const auto fields = split(line, '\t');
        if (fields.size() != 2) fail("Mass profile must contain exactly two tab-separated columns");
        const std::string key(fields[0]);
        if (std::find(seen.begin(), seen.end(), key) != seen.end()) fail("Duplicate mass profile key: " + key);
        seen.push_back(key);
        const Mass value = integer(fields[1], key);
        if (value < 0) fail("Negative mass profile value: " + key);
        if (key.size() == 4 && key.substr(0, 3) == "AA_" && alphabet.find(key[3]) != alphabet.npos) {
            if (!value) fail("Residue masses must be positive");
            p.aa[static_cast<unsigned char>(key[3])] = value;
        } else if (key == "SCALE") p.scale = value;
        else if (key == "INTERVAL_TOL") p.tolerance = value;
        else if (key == "WATER") p.water = value;
        else if (key == "OXIDATION") p.oxidation = value;
        else if (key == "ACETYLATION") p.acetylation = value;
        else if (key == "MAX_VARIABLE_MODS") {
            if (value != 3) fail("Frozen profile requires MAX_VARIABLE_MODS=3");
            p.max_mods = static_cast<int>(value);
        } else fail("Unknown mass profile key: " + key);
    }
    if (input.bad()) fail("Error reading mass profile: " + path);
    for (char c : alphabet) if (!p.aa[static_cast<unsigned char>(c)]) fail("Missing residue mass in profile");
    if (seen.size() != alphabet.size() + 6 || p.scale != 1000000000 || !p.water || !p.oxidation ||
        !p.acetylation || p.max_mods != 3 || p.tolerance != 20000000)
        fail("Mass profile is incomplete or differs from the frozen scale/tolerance/modification-count contract");
    return p;
}

struct Query {
    size_t id = 0, seed_interval = 0;
    std::string seed;
    std::vector<Mass> intervals;
    std::vector<std::pair<Mass, Mass>> windows;
    int seed_oxidations = 0;
    Mass seed_mass = 0;
};

bool near_mass(Mass actual, Mass target, Mass tolerance) {
    return actual >= target ? actual - target <= tolerance : target - actual <= tolerance;
}

std::vector<Query> load_queries(const std::string& path, const Profile& p) {
    std::ifstream input(path);
    if (!input) fail("Cannot open query TSV: " + path);
    std::string line;
    if (!std::getline(input, line)) fail("Empty query TSV");
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line != "pattern_id\tseed\tseed_interval\tinterval_mass_units\tprecursor_windows") fail("Incorrect query TSV header");
    std::vector<Query> result;
    while (std::getline(input, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const auto fields = split(line, '\t');
        if (fields.size() != 5) fail("Query TSV row must contain five columns");
        Query q;
        const Mass id = integer(fields[0], "pattern_id");
        const Mass interval = integer(fields[2], "seed_interval");
        if (id < 0 || interval < 1) fail("Pattern IDs must be nonnegative and seeds must exclude interval zero");
        q.id = static_cast<size_t>(id);
        q.seed_interval = static_cast<size_t>(interval);
        q.seed = fields[1];
        if (q.seed.empty()) fail("No-seed queries must not reach the engine");
        Mass maximum_mass = p.water;
        for (auto field : split(fields[3], ',')) {
            const Mass mass = integer(field, "interval_mass_units");
            if (mass <= 0) fail("Interval masses must be positive");
            maximum_mass = add_mass(maximum_mass, add_mass(mass, p.tolerance));
            q.intervals.push_back(mass);
        }
        if (q.seed_interval >= q.intervals.size() || q.seed.size() > q.intervals.size() - q.seed_interval)
            fail("Seed falls outside query intervals");
        for (size_t j = 0; j < q.seed.size(); ++j) {
            const unsigned char c = q.seed[j];
            if (!p.aa[c]) fail("Seed contains nonstandard or non-normalized residues");
            const Mass target = q.intervals[q.seed_interval + j];
            const bool plain = near_mass(p.aa[c], target, p.tolerance);
            const bool oxidized = c == 'M' && near_mass(add_mass(p.aa[c], p.oxidation), target, p.tolerance);
            if (plain == oxidized) fail("Seed interval must have exactly one compatible residue modification state");
            q.seed_oxidations += oxidized;
            q.seed_mass = add_mass(q.seed_mass, add_mass(p.aa[c], oxidized ? p.oxidation : 0));
        }
        for (auto window : split(fields[4], ';')) {
            const auto ends = split(window, ':');
            if (ends.size() != 2) fail("Invalid precursor window");
            const Mass lo = integer(ends[0], "precursor window lower bound");
            const Mass hi = integer(ends[1], "precursor window upper bound");
            if (lo < 0 || hi < lo) fail("Invalid closed precursor window bounds");
            q.windows.emplace_back(lo, hi);
        }
        std::sort(q.windows.begin(), q.windows.end());
        std::vector<std::pair<Mass, Mass>> merged;
        for (const auto& window : q.windows) {
            if (!merged.empty() && window.first <= merged.back().second)
                merged.back().second = std::max(merged.back().second, window.second);
            else merged.push_back(window);
        }
        q.windows.swap(merged);
        result.push_back(std::move(q));
    }
    if (input.bad()) fail("Error reading query TSV: " + path);
    std::sort(result.begin(), result.end(), [](const Query& a, const Query& b) { return a.id < b.id; });
    for (size_t i = 0; i < result.size(); ++i)
        if (result[i].id != i) fail("pattern_id must be consecutive from zero without duplicates");
    return result;
}

struct Node {
    std::array<int, 26> next;
    int failure = 0, output = -1;
    std::vector<size_t> owners;
    Node() { next.fill(-1); }
};

struct Automaton {
    std::vector<Node> nodes;
    size_t seeds = 0;
    explicit Automaton(const std::vector<Query>& queries) {
        nodes.emplace_back();
        for (const Query& q : queries) {
            int node = 0;
            for (unsigned char c : q.seed) {
                const int symbol = c - 'A';
                int next = nodes[node].next[symbol];
                if (next < 0) {
                    if (nodes.size() >= static_cast<size_t>(std::numeric_limits<int>::max())) fail("Seed index exceeds representable node count");
                    next = static_cast<int>(nodes.size());
                    nodes[node].next[symbol] = next;
                    nodes.emplace_back();
                }
                node = next;
            }
            if (nodes[node].owners.empty()) ++seeds;
            nodes[node].owners.push_back(q.id);
        }
        std::deque<int> queue;
        for (int c = 0; c < 26; ++c) {
            int& next = nodes[0].next[c];
            if (next < 0) next = 0;
            else queue.push_back(next);
        }
        while (!queue.empty()) {
            const int node = queue.front();
            queue.pop_front();
            const int fallback = nodes[node].failure;
            nodes[node].output = !nodes[fallback].owners.empty() ? fallback : nodes[fallback].output;
            for (int c = 0; c < 26; ++c) {
                int& next = nodes[node].next[c];
                if (next < 0) next = nodes[fallback].next[c];
                else {
                    nodes[next].failure = nodes[fallback].next[c];
                    queue.push_back(next);
                }
            }
        }
    }
};

struct MappedReference {
    int fd = -1;
    const char* data = nullptr;
    size_t size = 0;
    struct stat identity{};
    explicit MappedReference(const std::string& path) {
        fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) fail("Cannot open reference: " + path + ": " + std::strerror(errno));
        if (fstat(fd, &identity) != 0 || !S_ISREG(identity.st_mode) || identity.st_size <= 0 ||
            static_cast<uint64_t>(identity.st_size) > std::numeric_limits<size_t>::max()) {
            close(fd); fd = -1;
            fail("Reference must be a nonempty regular file of addressable size");
        }
        size = static_cast<size_t>(identity.st_size);
        void* mapping = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (mapping == MAP_FAILED) {
            close(fd); fd = -1;
            fail("Cannot mmap reference: " + std::string(std::strerror(errno)));
        }
        data = static_cast<const char*>(mapping);
        if (data[0] != '>') {
            munmap(const_cast<char*>(data), size); close(fd); data = nullptr; fd = -1;
            fail("Reference must be plain FASTA starting with a header (no compressed input)");
        }
    }
    ~MappedReference() {
        if (data) munmap(const_cast<char*>(data), size);
        if (fd >= 0) close(fd);
    }
    void check_unchanged(const std::string& path) const {
        struct stat now{}, named{};
        if (fstat(fd, &now) || stat(path.c_str(), &named) || now.st_size != identity.st_size ||
            now.st_mtim.tv_sec != identity.st_mtim.tv_sec || now.st_mtim.tv_nsec != identity.st_mtim.tv_nsec ||
            now.st_ctim.tv_sec != identity.st_ctim.tv_sec || now.st_ctim.tv_nsec != identity.st_ctim.tv_nsec ||
            named.st_dev != identity.st_dev || named.st_ino != identity.st_ino)
            fail("Reference changed during scanning");
    }
};

class Affinity {
    cpu_set_t* mask_ = nullptr;
    size_t count_ = 0, bytes_ = 0;
public:
    std::vector<size_t> cpus;
    Affinity() {
        count_ = 128;
        while (true) {
            bytes_ = CPU_ALLOC_SIZE(count_);
            mask_ = CPU_ALLOC(count_);
            if (!mask_) fail("Cannot allocate affinity mask");
            CPU_ZERO_S(bytes_, mask_);
            if (sched_getaffinity(0, bytes_, mask_) == 0) break;
            const int error = errno;
            CPU_FREE(mask_); mask_ = nullptr;
            if (error != EINVAL || count_ > (1u << 20)) fail("Cannot read allocated CPU affinity");
            count_ *= 2;
        }
        for (size_t i = 0; i < count_; ++i) if (CPU_ISSET_S(i, bytes_, mask_)) cpus.push_back(i);
        if (cpus.empty()) fail("Allocated CPU affinity is empty");
    }
    ~Affinity() { if (mask_) CPU_FREE(mask_); }
    void bind(size_t worker) const {
        cpu_set_t* selected = CPU_ALLOC(count_);
        if (!selected) fail("Cannot allocate worker affinity mask");
        CPU_ZERO_S(bytes_, selected);
        CPU_SET_S(cpus[worker % cpus.size()], bytes_, selected);
        const int error = pthread_setaffinity_np(pthread_self(), bytes_, selected);
        CPU_FREE(selected);
        if (error) fail("Cannot bind worker CPU: " + std::string(std::strerror(error)));
    }
};

struct Counts {
    uint64_t records = 0, bases = 0, seed_occurrences = 0, candidates = 0;
    uint64_t verified_occurrences = 0, deduplicated_hits = 0;
    Counts& operator+=(const Counts& other) {
        records += other.records; bases += other.bases; seed_occurrences += other.seed_occurrences;
        candidates += other.candidates; verified_occurrences += other.verified_occurrences;
        deduplicated_hits += other.deduplicated_hits;
        return *this;
    }
};

struct State {
    size_t position;
    int oxidations;
    bool acetylated;
    Mass mass;
    auto key() const { return std::tie(position, oxidations, acetylated, mass); }
    bool operator<(const State& other) const { return key() < other.key(); }
    bool operator==(const State& other) const { return key() == other.key(); }
};

struct Form {
    size_t start, end;
    int oxidations;
    bool acetylated;
    Mass mass;
    auto key() const { return std::tie(start, end, oxidations, acetylated, mass); }
    bool operator<(const Form& other) const { return key() < other.key(); }
    bool operator==(const Form& other) const { return key() == other.key(); }
};

struct Scratch {
    std::string sequence;
    std::vector<State> left, next_left, right, next_right;
    std::vector<Form> forms;
};

template<class T> void unique_states(std::vector<T>& states) {
    std::sort(states.begin(), states.end());
    states.erase(std::unique(states.begin(), states.end()), states.end());
}

// Each state describes a contiguous prefix/suffix, not an assumed query offset.
// Equal position/modification states have identical masses regardless of the
// internal interval partition, so merging these states preserves all forms.
void extend(const std::string& sequence, const Profile& p, Mass target, bool backward,
            bool first_interval, int budget, const std::vector<State>& current,
            std::vector<State>& next, const std::atomic<bool>& stop) {
    next.clear();
    const Mass high = add_mass(target, p.tolerance);
    for (const State& state : current) {
        if (stop.load(std::memory_order_relaxed)) return;
        Mass base = 0;
        int methionines = 0;
        size_t position = state.position;
        while (backward ? position > 0 : position < sequence.size()) {
            const size_t residue = backward ? --position : position++;
            const unsigned char c = sequence[residue];
            if (!p.aa[c] || p.aa[c] > high - base) break;
            base += p.aa[c];
            if (c == 'M' && methionines < p.max_mods) ++methionines;
            const int available = budget - state.oxidations - static_cast<int>(state.acetylated);
            for (int ox = 0; ox <= std::min(methionines, available); ++ox) {
                Mass modified = base;
                for (int k = 0; k < ox; ++k) modified = add_mass(modified, p.oxidation);
                if (modified > high) break;
                if (near_mass(modified, target, p.tolerance))
                    next.push_back({position, state.oxidations + ox, state.acetylated, add_mass(state.mass, modified)});
                if (first_interval && !state.acetylated && ox < available &&
                    (position == 0 || (position == 1 && sequence[0] == 'M'))) {
                    const Mass acetylated = add_mass(modified, p.acetylation);
                    if (near_mass(acetylated, target, p.tolerance))
                        next.push_back({position, state.oxidations + ox, true, add_mass(state.mass, acetylated)});
                }
            }
        }
    }
    unique_states(next);
}

bool in_windows(Mass mass, const Query& q) {
    const auto it = std::upper_bound(q.windows.begin(), q.windows.end(), mass,
        [](Mass m, const std::pair<Mass, Mass>& window) { return m < window.first; });
    return it != q.windows.begin() && mass <= std::prev(it)->second;
}

void verify(const Query& q, size_t seed_end, const Profile& p, Scratch& scratch,
            std::string_view protein, Mass taxid, std::ofstream& output, Counts& counts,
            const std::atomic<bool>& stop) {
    ++counts.candidates;
    if (q.seed_oxidations > p.max_mods) return;
    const size_t seed_start = seed_end - q.seed.size();
    const int budget = p.max_mods - q.seed_oxidations;
    scratch.left.clear();
    scratch.left.push_back({seed_start, 0, false, 0});
    for (size_t i = q.seed_interval; i > 0 && !scratch.left.empty(); --i) {
        extend(scratch.sequence, p, q.intervals[i - 1], true, i == 1, budget,
               scratch.left, scratch.next_left, stop);
        scratch.left.swap(scratch.next_left);
    }
    if (scratch.left.empty() || stop.load(std::memory_order_relaxed)) return;
    scratch.right.clear();
    scratch.right.push_back({seed_end, 0, false, 0});
    for (size_t i = q.seed_interval + q.seed.size(); i < q.intervals.size() && !scratch.right.empty(); ++i) {
        extend(scratch.sequence, p, q.intervals[i], false, false, budget,
               scratch.right, scratch.next_right, stop);
        scratch.right.swap(scratch.next_right);
    }
    scratch.forms.clear();
    for (const State& left : scratch.left) {
        if (stop.load(std::memory_order_relaxed)) return;
        for (const State& right : scratch.right) {
            const int ox = left.oxidations + q.seed_oxidations + right.oxidations;
            if (ox + static_cast<int>(left.acetylated) > p.max_mods) continue;
            const Mass mass = add_mass(add_mass(left.mass, q.seed_mass), add_mass(right.mass, p.water));
            if (in_windows(mass, q)) scratch.forms.push_back({left.position, right.position, ox, left.acetylated, mass});
        }
    }
    // Different interval partitions or oxidation allocations can describe the
    // same occurrence/form. Collapse only those, never another coordinate,
    // target mass, query owner, or raw TaxID. Shard output remains streaming.
    unique_states(scratch.forms);
    for (const Form& form : scratch.forms) {
        output << q.id << '\t' << taxid << '\t' << form.mass << '\t' << protein << '\t'
               << form.start << '\t' << form.end << '\t' << form.oxidations << '\t'
               << static_cast<int>(form.acetylated) << "\t1\n";
        ++counts.verified_occurrences;
        ++counts.deduplicated_hits;
    }
    if (!output) fail("Failed writing shard hit rows");
}

struct Header {
    std::string_view protein;
    Mass taxid = 0;
};

Header parse_header(std::string_view text, bool uniref, size_t offset) {
    Header result;
    size_t position = 0;
    size_t taxids = 0;
    while (position < text.size()) {
        while (position < text.size() && whitespace(text[position])) ++position;
        const size_t start = position;
        while (position < text.size() && !whitespace(text[position])) {
            const unsigned char c = text[position];
            if (c < 32 || c == 127) fail("Control character in FASTA header at byte " + std::to_string(offset));
            ++position;
        }
        if (start == position) break;
        const auto token = text.substr(start, position - start);
        if (result.protein.empty()) result.protein = token;
        if (uniref && token.substr(0, 6) == "TaxID=") {
            ++taxids;
            result.taxid = integer(token.substr(6), "UniRef TaxID");
            if (result.taxid <= 0) fail("UniRef TaxID must be positive at byte " + std::to_string(offset));
        }
    }
    if (result.protein.empty()) fail("Empty FASTA protein header at byte " + std::to_string(offset));
    if (uniref && taxids != 1) fail("UniRef header must have exactly one positive TaxID token at byte " + std::to_string(offset));
    return result;
}

size_t next_header(const MappedReference& reference, size_t position, size_t limit) {
    while (position < limit) {
        const void* found = std::memchr(reference.data + position, '>', limit - position);
        if (!found) return limit;
        const size_t offset = static_cast<const char*>(found) - reference.data;
        if (offset == 0 || reference.data[offset - 1] == '\n') return offset;
        position = offset + 1;
    }
    return limit;
}

Counts scan_shard(size_t shard, const Options& opts, const Profile& profile,
                  const MappedReference& reference, const std::vector<Query>& queries,
                  const Automaton& automaton, Scratch& scratch, const std::atomic<bool>& stop) {
    const size_t begin = static_cast<size_t>(static_cast<unsigned __int128>(reference.size) * shard / opts.shards);
    const size_t end = static_cast<size_t>(static_cast<unsigned __int128>(reference.size) * (shard + 1) / opts.shards);
    const size_t selected_end = opts.fraction == 1.0 ? end : begin +
        static_cast<size_t>(std::floor(static_cast<long double>(end - begin) * opts.fraction));
    const auto final_path = std::filesystem::path(opts.output) / ("shard_" + std::to_string(shard) + ".tsv");
    const auto partial_path = final_path.string() + ".part";
    std::ofstream output(partial_path, std::ios::out | std::ios::trunc);
    if (!output) fail("Cannot create shard output: " + partial_path);
    output << "pattern_id\ttaxid\tneutral_mass_units\tprotein\tstart\tend\toxidations\tacetylated\toccurrences\n";
    Counts counts;
    size_t header_start = next_header(reference, begin, selected_end);
    while (header_start < selected_end) {
        if (stop.load(std::memory_order_relaxed)) fail("Shard cancelled following worker failure");
        const char* line_end = static_cast<const char*>(std::memchr(reference.data + header_start, '\n', reference.size - header_start));
        const size_t header_end = line_end ? static_cast<size_t>(line_end - reference.data) : reference.size;
        const Header header = parse_header(std::string_view(reference.data + header_start + 1, header_end - header_start - 1), opts.kind == "uniref100", header_start);
        const size_t sequence_start = header_end < reference.size ? header_end + 1 : reference.size;
        const size_t record_end = next_header(reference, sequence_start, reference.size);
        scratch.sequence.clear();
        for (size_t i = sequence_start; i < record_end; ++i) {
            unsigned char c = reference.data[i];
            if (whitespace(static_cast<char>(c))) continue;
            if (c >= 'a' && c <= 'z') c -= 'a' - 'A';
            if (c == 'L') c = 'I';
            scratch.sequence.push_back(static_cast<char>(c));
        }
        if (scratch.sequence.empty()) fail("Empty FASTA sequence at byte " + std::to_string(header_start));
        ++counts.records;
        counts.bases += scratch.sequence.size();
        int node = 0;
        for (size_t i = 0; i < scratch.sequence.size(); ++i) {
            if ((i & 4095) == 0 && stop.load(std::memory_order_relaxed)) fail("Shard cancelled following worker failure");
            const unsigned char c = scratch.sequence[i];
            if (!profile.aa[c]) { node = 0; continue; }
            node = automaton.nodes[node].next[c - 'A'];
            for (int matched = node; matched >= 0; matched = automaton.nodes[matched].output) {
                const auto& owners = automaton.nodes[matched].owners;
                if (!owners.empty()) ++counts.seed_occurrences;
                for (size_t owner : owners)
                    verify(queries[owner], i + 1, profile, scratch, header.protein, header.taxid, output, counts, stop);
            }
        }
        header_start = record_end;
    }
    if (stop.load(std::memory_order_relaxed)) fail("Shard cancelled following worker failure");
    output.flush();
    if (!output) fail("Cannot flush shard output: " + partial_path);
    output.close();
    if (!output) fail("Cannot close shard output: " + partial_path);
    std::filesystem::rename(partial_path, final_path);
    return counts;
}

double cpu_seconds() {
    struct rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage)) fail("getrusage failed");
    return usage.ru_utime.tv_sec + usage.ru_utime.tv_usec / 1e6 + usage.ru_stime.tv_sec + usage.ru_stime.tv_usec / 1e6;
}

void prepare_output(const std::string& directory) {
    std::filesystem::create_directories(directory);
    for (const auto& entry : std::filesystem::directory_iterator(directory)) {
        const auto name = entry.path().filename().string();
        if (name == "stats.json" || name == "stats.json.part" || name.rfind("shard_", 0) == 0)
            fail("Output directory contains existing scan products; use a fresh directory: " + directory);
    }
}

int run(int argc, char** argv) {
    const auto started = Clock::now();
    const double cpu_started = cpu_seconds();
    const Options opts = options(argc, argv);
    const Profile profile = load_profile(opts.profile);
    const std::vector<Query> queries = load_queries(opts.queries, profile);
    const Automaton automaton(queries);
    const MappedReference reference(opts.reference);
    const Affinity affinity;
    prepare_output(opts.output);
    const auto scan_started = Clock::now();
    const double initialization_seconds = std::chrono::duration<double>(scan_started - started).count();
    std::cout << "scan_mode=" << (opts.fraction == 1.0 ? "full" : "sampled")
              << " reference_kind=" << opts.kind << " sample_fraction=" << std::setprecision(17) << opts.fraction
              << " threads=" << opts.threads << " allocated_cpus=" << affinity.cpus.size()
              << " shards=" << opts.shards << " queries=" << queries.size() << " seeds=" << automaton.seeds << std::endl;
    std::atomic<size_t> next_shard{0}, completed{0};
    std::atomic<bool> stop{false};
    std::exception_ptr failure;
    std::mutex message_mutex;
    std::vector<Counts> counts(opts.shards);
    std::vector<std::thread> workers;
    workers.reserve(opts.threads);
    auto capture_failure = [&](std::exception_ptr error) {
        stop.store(true, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lock(message_mutex);
        if (!failure) failure = error;
    };
    try {
        for (size_t worker = 0; worker < opts.threads; ++worker) {
            workers.emplace_back([&, worker] {
                try {
                    affinity.bind(worker);
                    Scratch scratch;
                    while (!stop.load(std::memory_order_relaxed)) {
                        const size_t shard = next_shard.fetch_add(1, std::memory_order_relaxed);
                        if (shard >= opts.shards) break;
                        counts[shard] = scan_shard(shard, opts, profile, reference, queries, automaton, scratch, stop);
                        const size_t done = completed.fetch_add(1, std::memory_order_relaxed) + 1;
                        std::lock_guard<std::mutex> lock(message_mutex);
                        std::cout << "shard=" << shard << " completed=" << done << '/' << opts.shards
                                  << " records=" << counts[shard].records << " bases=" << counts[shard].bases
                                  << " seed_occurrences=" << counts[shard].seed_occurrences
                                  << " candidates=" << counts[shard].candidates
                                  << " verified_occurrences=" << counts[shard].verified_occurrences
                                  << " elapsed_seconds=" << std::chrono::duration<double>(Clock::now() - started).count()
                                  << std::endl;
                    }
                } catch (...) { capture_failure(std::current_exception()); }
            });
        }
    } catch (...) { capture_failure(std::current_exception()); }
    for (auto& worker : workers) if (worker.joinable()) worker.join();
    if (failure) std::rethrow_exception(failure);
    if (completed.load() != opts.shards) fail("Not all reference shards completed");
    reference.check_unchanged(opts.reference);
    Counts total;
    for (const auto& shard : counts) total += shard;
    struct rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage)) fail("getrusage failed");
    const double elapsed = std::chrono::duration<double>(Clock::now() - started).count();
    const double scan_seconds = std::chrono::duration<double>(Clock::now() - scan_started).count();
    const double cpu = cpu_seconds() - cpu_started;
    const auto final_path = std::filesystem::path(opts.output) / "stats.json";
    const auto partial_path = final_path.string() + ".part";
    std::ofstream stats(partial_path, std::ios::out | std::ios::trunc);
    if (!stats) fail("Cannot create statistics output");
    stats << std::setprecision(17) << "{\n"
          << "  \"reference_kind\": " << json_string(opts.kind) << ",\n"
          << "  \"path\": " << json_string(opts.reference) << ",\n"
          << "  \"size\": " << reference.size << ",\n"
          << "  \"query_count\": " << queries.size() << ",\n"
          << "  \"seed_count\": " << automaton.seeds << ",\n"
          << "  \"threads\": " << opts.threads << ",\n"
          << "  \"shards\": " << opts.shards << ",\n"
          << "  \"sample_fraction\": " << opts.fraction << ",\n"
          << "  \"scan_mode\": \"" << (opts.fraction == 1.0 ? "full" : "sampled") << "\",\n"
          << "  \"complete\": " << (opts.fraction == 1.0 ? "true" : "false") << ",\n"
          << "  \"records\": " << total.records << ",\n"
          << "  \"bases\": " << total.bases << ",\n"
          << "  \"seed_occurrences\": " << total.seed_occurrences << ",\n"
          << "  \"candidates\": " << total.candidates << ",\n"
          << "  \"verified_occurrences\": " << total.verified_occurrences << ",\n"
          << "  \"deduplicated_hits\": " << total.deduplicated_hits << ",\n"
          << "  \"elapsed_seconds\": " << elapsed << ",\n"
          << "  \"initialization_seconds\": " << initialization_seconds << ",\n"
          << "  \"scan_seconds\": " << scan_seconds << ",\n"
          << "  \"cpu_seconds\": " << cpu << ",\n"
          << "  \"peak_rss_kib\": " << usage.ru_maxrss << "\n}\n";
    stats.flush();
    if (!stats) fail("Cannot flush statistics output");
    stats.close();
    if (!stats) fail("Cannot close statistics output");
    std::filesystem::rename(partial_path, final_path);
    std::cout << "finished scan_mode=" << (opts.fraction == 1.0 ? "full" : "sampled")
              << " records=" << total.records << " bases=" << total.bases
              << " verified_occurrences=" << total.verified_occurrences << " elapsed_seconds=" << elapsed << std::endl;
    return 0;
}
} // namespace

int main(int argc, char** argv) {
    try { return run(argc, argv); }
    catch (const std::exception& error) { std::cerr << "anchor_mapping_engine: " << error.what() << std::endl; }
    catch (...) { std::cerr << "anchor_mapping_engine: unknown failure" << std::endl; }
    return 1;
}
