package app.dofit;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileReader;
import java.io.IOException;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;

/** What Dofit knows about the phone: memory, CPU groups (big and little cores), CPU features
 *  and the chip's name. Ported from dofit/hardware.py (Android part). Pure Java: reads /proc and
 *  /sys, so it also runs in plain JVM tests with a fake root folder. */
final class PhoneSpec {
    static final long GiB = 1L << 30;

    // Android closes background apps when a foreground app needs memory, so what a phone can
    // give one app is more than MemAvailable says right now; about 55% of the RAM in practice.
    static final double ANDROID_USABLE = 0.55;
    // ...and leave this much (at least 1.5 GiB) so Android does not close Dofit itself.
    static final double ANDROID_RESERVE_SHARE = 0.12;

    // ARM's small power-saving cores (CPU part in /proc/cpuinfo, implementer 0x41). llama.cpp
    // threads on them hold the big cores back: every thread waits for the slowest one.
    static final Set<Integer> LITTLE_PARTS = new HashSet<Integer>();
    static {
        LITTLE_PARTS.add(0xd03);  // Cortex-A53
        LITTLE_PARTS.add(0xd04);  // A35
        LITTLE_PARTS.add(0xd05);  // A55
        LITTLE_PARTS.add(0xd46);  // A510
        LITTLE_PARTS.add(0xd80);  // A520
    }
    static final double LITTLE_FREQ = 0.7;  // without CPU parts: below 70% of the top clock

    static final Map<String, String> SNAPDRAGON = new HashMap<String, String>();
    static {
        SNAPDRAGON.put("SM8450", "Snapdragon 8 Gen 1");
        SNAPDRAGON.put("SM8475", "Snapdragon 8+ Gen 1");
        SNAPDRAGON.put("SM8550", "Snapdragon 8 Gen 2");
        SNAPDRAGON.put("SM8650", "Snapdragon 8 Gen 3");
        SNAPDRAGON.put("SM8750", "Snapdragon 8 Elite");
    }

    String device = "Android phone";
    String chip = "";
    String android = "";
    long ramTotal;
    long ramFreeNow;      // MemAvailable right now
    int bigCores;
    int littleCores;
    long topFreqKHz;      // fastest core's top clock
    Set<String> features = new HashSet<String>();   // CPU features that every core has

    boolean has(String f) {
        return features.contains(f);
    }

    boolean dotprod() {
        return has("asimddp");
    }

    boolean fp16() {
        return has("asimdhp") || has("fphp");
    }

    boolean i8mm() {
        return has("i8mm");
    }

    /** RAM a model may use: max(free now, 55% of RAM) minus what is kept free. */
    long modelBudget() {
        return Math.max(0, Math.max(ramFreeNow, (long) (ramTotal * ANDROID_USABLE)) - reserve());
    }

    long reserve() {
        return Math.max((long) (1.5 * GiB), (long) (ramTotal * ANDROID_RESERVE_SHARE));
    }

    // More threads gain nothing (memory is the limit) and leave no core for Android: on an 8-core
    // Dimensity 9400 chip Qwen3 4B ran at 9.6 tok/s with 8 threads, 12.0 with 6, 11.5 with 4.
    static final int MAX_THREADS = 6;

    /** llama.cpp threads: the big cores (little ones would slow every step down). */
    int threads() {
        int t = bigCores > 0 ? bigCores : Runtime.getRuntime().availableProcessors();
        return Math.max(1, Math.min(t, MAX_THREADS));
    }

    /** Which engine build this CPU can run, fastest first. */
    List<String> engineVariants() {
        List<String> v = new ArrayList<String>();
        if (dotprod() && fp16() && i8mm()) {
            v.add("v86");
        }
        if (dotprod() && fp16()) {
            v.add("v82");
        }
        v.add("v8");
        return v;
    }

    /** A first guess of how many bytes per second this phone reads from memory while
     *  generating (the main limit on speed), before any chat has measured it. */
    double guessedBandwidth() {
        double ghz = topFreqKHz / 1e6;
        if (i8mm() && ghz >= 2.8) {
            return 25e9;    // recent flagship (LPDDR5/5X)
        }
        if (dotprod() && ghz >= 2.6) {
            return 15e9;
        }
        if (dotprod()) {
            return 9e9;
        }
        return 5e9;
    }

    // ---- detection ---------------------------------------------------------------------

    static PhoneSpec detect(String root) {
        PhoneSpec p = new PhoneSpec();
        Map<String, Long> mi = meminfo(read(root + "/proc/meminfo"));
        p.ramTotal = mi.containsKey("MemTotal") ? mi.get("MemTotal") : 0;
        p.ramFreeNow = mi.containsKey("MemAvailable") ? mi.get("MemAvailable") : 0;
        String cpuinfo = read(root + "/proc/cpuinfo");
        p.features = commonFeatures(cpuinfo);
        Map<Integer, Long> freqs = new TreeMap<Integer, Long>();
        File[] dirs = new File(root + "/sys/devices/system/cpu").listFiles();
        if (dirs != null) {
            for (File d : dirs) {
                String n = d.getName();
                if (!n.matches("cpu[0-9]+")) {
                    continue;
                }
                String f = read(d.getPath() + "/cpufreq/cpuinfo_max_freq").trim();
                freqs.put(Integer.parseInt(n.substring(3)), f.matches("[0-9]+") ? Long.parseLong(f) : 0L);
            }
        }
        Map<Integer, int[]> parts = parts(cpuinfo);
        long top = 0;
        for (long f : freqs.values()) {
            top = Math.max(top, f);
        }
        p.topFreqKHz = top;
        int little = 0;
        for (Map.Entry<Integer, Long> e : freqs.entrySet()) {
            int[] ip = parts.get(e.getKey());
            boolean isLittle = ip != null ? ip[0] == 0x41 && LITTLE_PARTS.contains(ip[1])
                    : top > 0 && e.getValue() < LITTLE_FREQ * top;
            if (isLittle) {
                little++;
            }
        }
        int total = freqs.isEmpty() ? Runtime.getRuntime().availableProcessors() : freqs.size();
        if (total > little) {
            p.bigCores = total - little;
            p.littleCores = little;
        } else {
            p.bigCores = total;
            p.littleCores = 0;
        }
        p.chip = hardwareLine(cpuinfo);
        return p;
    }

    /** A readable chip name from ro.soc.model / ro.soc.manufacturer (Build.SOC_MODEL ...). */
    static String chipName(String socModel, String socMaker, String fallback) {
        if (socModel != null && !socModel.isEmpty() && !socModel.equalsIgnoreCase("unknown")) {
            String known = SNAPDRAGON.get(socModel.toUpperCase());
            if (known != null) {
                return known + " (" + socModel + ")";
            }
            if (socMaker != null && !socMaker.isEmpty() && !socMaker.equalsIgnoreCase("unknown")
                    && !socMaker.equalsIgnoreCase("QTI") && !socMaker.equalsIgnoreCase("QCOM")) {
                return socMaker + " " + socModel;
            }
            return socModel;
        }
        return fallback == null ? "" : fallback;
    }

    static Map<String, Long> meminfo(String text) {
        Map<String, Long> m = new HashMap<String, Long>();
        for (String line : text.split("\n")) {
            String[] kv = line.split(":", 2);
            if (kv.length < 2) {
                continue;
            }
            String[] v = kv[1].trim().split("\\s+");
            try {
                long n = Long.parseLong(v[0]);
                m.put(kv[0].trim(), v.length > 1 && v[1].equalsIgnoreCase("kB") ? n * 1024 : n);
            } catch (NumberFormatException ignored) {
                // not a number line
            }
        }
        return m;
    }

    /** {cpu number: {implementer, part}} from /proc/cpuinfo on ARM. */
    static Map<Integer, int[]> parts(String text) {
        Map<Integer, int[]> out = new HashMap<Integer, int[]>();
        Integer cpu = null;
        int impl = -1;
        for (String line : text.split("\n")) {
            String[] kv = line.split(":", 2);
            if (kv.length < 2) {
                continue;
            }
            String k = kv[0].trim().toLowerCase();
            String v = kv[1].trim();
            try {
                if (k.equals("processor")) {
                    cpu = Integer.parseInt(v);
                    impl = -1;
                } else if (k.equals("cpu implementer")) {
                    impl = Integer.decode(v);
                } else if (k.equals("cpu part") && cpu != null) {
                    out.put(cpu, new int[] {impl, Integer.decode(v)});
                }
            } catch (NumberFormatException ignored) {
                // skip
            }
        }
        return out;
    }

    /** The CPU features every core lists (threads may run on any core). */
    static Set<String> commonFeatures(String cpuinfo) {
        Set<String> common = null;
        for (String line : cpuinfo.split("\n")) {
            String[] kv = line.split(":", 2);
            if (kv.length < 2 || !kv[0].trim().equalsIgnoreCase("features")) {
                continue;
            }
            Set<String> f = new HashSet<String>();
            for (String w : kv[1].trim().split("\\s+")) {
                f.add(w);
            }
            if (common == null) {
                common = f;
            } else {
                common.retainAll(f);
            }
        }
        return common == null ? new HashSet<String>() : common;
    }

    static String hardwareLine(String cpuinfo) {
        for (String line : cpuinfo.split("\n")) {
            if (line.toLowerCase().startsWith("hardware")) {
                String[] kv = line.split(":", 2);
                if (kv.length == 2) {
                    return kv[1].trim();
                }
            }
        }
        return "";
    }

    static String read(String path) {
        StringBuilder b = new StringBuilder();
        BufferedReader r = null;
        try {
            r = new BufferedReader(new FileReader(path));
            String line;
            while ((line = r.readLine()) != null) {
                b.append(line).append('\n');
            }
        } catch (IOException e) {
            return "";
        } finally {
            if (r != null) {
                try {
                    r.close();
                } catch (IOException ignored) {
                    // nothing
                }
            }
        }
        return b.toString();
    }
}
