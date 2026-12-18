package app.dofit;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/** Which CPU cores the engine may run on. Some phones (Xiaomi's HyperOS) keep an app's worker
 *  threads on a few cores, and a program started from such a thread inherits the limit. llama.cpp
 *  with more threads than cores then spends its time waiting: 0.1 tok/s instead of 12 on a
 *  Xiaomi 15T Pro (8 threads on 3 cores). */
final class CpuLimit {
    private static final String TASKSET = "/system/bin/taskset";
    private static final String[] STATUS = {"cat", "/proc/self/status"};

    final List<String> prefix;   // put before the engine's command (empty: nothing to lift)
    final int threads;

    private CpuLimit(List<String> prefix, int threads) {
        this.prefix = prefix;
        this.threads = threads;
    }

    /** Runs a short program and returns its output, or "" when it fails. */
    interface Runner {
        String run(List<String> command);
    }

    /** @param want  threads the phone should use
     *  @param cores all cores of the phone */
    static CpuLimit find(int want, int cores, Runner r) {
        List<String> none = new ArrayList<String>();
        int now = allowed(r.run(Arrays.asList(STATUS)));
        if (now <= 0 || now >= want) {
            return new CpuLimit(none, want);       // no limit in the way (or unknown)
        }
        if (cores > 0 && cores < 63) {
            List<String> lift = Arrays.asList(TASKSET, Long.toHexString((1L << cores) - 1));
            List<String> probe = new ArrayList<String>(lift);
            probe.addAll(Arrays.asList(STATUS));
            int lifted = allowed(r.run(probe));
            if (lifted > now) {
                return new CpuLimit(lift, Math.min(want, lifted));
            }
        }
        return new CpuLimit(none, now);            // live with it: one thread per core
    }

    /** Number of cores in the "Cpus_allowed_list:  0-3,6" line of /proc/self/status; 0: unknown. */
    static int allowed(String status) {
        for (String line : status.split("\n")) {
            if (!line.startsWith("Cpus_allowed_list:")) {
                continue;
            }
            int n = 0;
            try {
                for (String part : line.substring(line.indexOf(':') + 1).trim().split(",")) {
                    String[] ends = part.trim().split("-");
                    n += Integer.parseInt(ends[ends.length - 1]) - Integer.parseInt(ends[0]) + 1;
                }
            } catch (NumberFormatException e) {
                return 0;
            }
            return n;
        }
        return 0;
    }

    static final Runner PROGRAM = new Runner() {
        public String run(List<String> command) {
            try {
                ProcessBuilder pb = new ProcessBuilder(command);
                pb.redirectErrorStream(true);
                Process p = pb.start();
                p.getOutputStream().close();
                ByteArrayOutputStream out = new ByteArrayOutputStream();
                InputStream in = p.getInputStream();
                byte[] buf = new byte[4096];
                int k;
                while ((k = in.read(buf)) > 0) {
                    out.write(buf, 0, k);
                }
                return p.waitFor() == 0 ? out.toString("UTF-8") : "";
            } catch (IOException e) {
                return "";
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                return "";
            }
        }
    };
}
