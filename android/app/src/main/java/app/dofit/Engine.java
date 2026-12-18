package app.dofit;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.nio.charset.Charset;
import java.util.ArrayDeque;
import java.util.List;
import java.util.Locale;

/** Runs the llama.cpp chat engine (dofit_engine) as a child process and turns its output
 *  lines into events. Pure Java, so the same class is tested on a computer with an emulator.
 *  Listener methods are called on the engine's reader thread. */
final class Engine {
    interface Listener {
        void onReady(int nCtx, int threads, long loadMs, String desc);
        void onToken(String text);
        void onDone(Stats s);
        void onInfo(String text);
        void onError(String text);
        /** The engine stopped. ready: it had loaded the model. */
        void onExit(int code, boolean ready, String stderrTail);
    }

    static final class Stats {
        int genTokens, promptTokens, ctxUsed;
        double genTokS, promptTokS;
        boolean stopped;

        String line() {
            if (genTokens <= 1) {
                return "";
            }
            return String.format(Locale.US, "%.1f tok/s · %d tokens", genTokS, genTokens);
        }
    }

    private static final Charset UTF8 = Charset.forName("UTF-8");

    private Process proc;
    private OutputStream stdin;
    private volatile boolean ready;
    private volatile boolean busy;
    private final ArrayDeque<String> errTail = new ArrayDeque<String>();

    boolean isReady() {
        return ready;
    }

    boolean isBusy() {
        return busy;
    }

    synchronized void start(List<String> command, final Listener l) throws IOException {
        stop();
        ready = false;
        busy = false;
        ProcessBuilder pb = new ProcessBuilder(command);
        final Process p = pb.start();
        proc = p;
        stdin = p.getOutputStream();
        Thread err = new Thread(new Runnable() {
            public void run() {
                try {
                    BufferedReader r = new BufferedReader(new InputStreamReader(p.getErrorStream(), UTF8));
                    String line;
                    while ((line = r.readLine()) != null) {
                        synchronized (errTail) {
                            errTail.addLast(line);
                            while (errTail.size() > 20) {
                                errTail.removeFirst();
                            }
                        }
                    }
                } catch (IOException ignored) {
                    // process ended
                }
            }
        }, "engine-stderr");
        err.setDaemon(true);
        err.start();
        Thread out = new Thread(new Runnable() {
            public void run() {
                boolean wasReady = false;
                try {
                    BufferedReader r = new BufferedReader(new InputStreamReader(p.getInputStream(), UTF8));
                    String line;
                    while ((line = r.readLine()) != null) {
                        int sp = line.indexOf(' ');
                        String kind = sp < 0 ? line : line.substring(0, sp);
                        String arg = sp < 0 ? "" : line.substring(sp + 1);
                        if (kind.equals("TOK")) {
                            l.onToken(unescape(arg));
                        } else if (kind.equals("READY")) {
                            String[] f = arg.split(" ", 5);
                            ready = true;
                            wasReady = true;
                            l.onReady(parseInt(f, 0), parseInt(f, 1), parseInt(f, 2),
                                    f.length > 4 ? unescape(f[4]) : "");
                        } else if (kind.equals("DONE")) {
                            String[] f = arg.split(" ");
                            Stats s = new Stats();
                            s.genTokens = parseInt(f, 0);
                            s.genTokS = parseDouble(f, 1);
                            s.promptTokens = parseInt(f, 2);
                            s.promptTokS = parseDouble(f, 3);
                            s.ctxUsed = parseInt(f, 4);
                            s.stopped = parseInt(f, 5) == 1;
                            busy = false;
                            l.onDone(s);
                        } else if (kind.equals("INFO")) {
                            l.onInfo(unescape(arg));
                        } else if (kind.equals("ERR")) {
                            busy = false;
                            l.onError(unescape(arg));
                        }
                    }
                } catch (IOException ignored) {
                    // process ended
                }
                int code;
                try {
                    code = p.waitFor();
                } catch (InterruptedException e) {
                    code = -1;
                }
                ready = false;
                busy = false;
                String tail;
                synchronized (errTail) {
                    StringBuilder b = new StringBuilder();
                    for (String s : errTail) {
                        b.append(s).append('\n');
                    }
                    tail = b.toString().trim();
                }
                l.onExit(code, wasReady, tail);
            }
        }, "engine-stdout");
        out.setDaemon(true);
        out.start();
    }

    void setSystem(String text) {
        send("SYS " + escape(text));
    }

    void ask(String text) {
        busy = true;
        send("USER " + escape(text));
    }

    void stopReply() {
        send("STOP");
    }

    void reset() {
        send("RESET");
    }

    synchronized void stop() {
        if (proc != null) {
            send("QUIT");
            try {
                stdin.close();
            } catch (IOException ignored) {
                // already closed
            }
            final Process p = proc;
            proc = null;
            stdin = null;
            ready = false;
            // give it a moment to exit by itself, then make sure
            Thread t = new Thread(new Runnable() {
                public void run() {
                    try {
                        Thread.sleep(1500);
                    } catch (InterruptedException ignored) {
                        // fine
                    }
                    p.destroy();
                }
            });
            t.setDaemon(true);
            t.start();
        }
    }

    private synchronized void send(String line) {
        if (stdin == null) {
            return;
        }
        try {
            stdin.write((line + "\n").getBytes(UTF8));
            stdin.flush();
        } catch (IOException ignored) {
            // the exit event reports what happened
        }
    }

    static String escape(String s) {
        StringBuilder b = new StringBuilder(s.length() + 8);
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c == '\\') {
                b.append("\\\\");
            } else if (c == '\n') {
                b.append("\\n");
            } else if (c == '\r') {
                b.append("\\r");
            } else {
                b.append(c);
            }
        }
        return b.toString();
    }

    static String unescape(String s) {
        StringBuilder b = new StringBuilder(s.length());
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c == '\\' && i + 1 < s.length()) {
                char n = s.charAt(++i);
                b.append(n == 'n' ? '\n' : n == 'r' ? '\r' : n);
            } else {
                b.append(c);
            }
        }
        return b.toString();
    }

    private static int parseInt(String[] f, int i) {
        try {
            return i < f.length ? Integer.parseInt(f[i].trim()) : 0;
        } catch (NumberFormatException e) {
            return 0;
        }
    }

    private static double parseDouble(String[] f, int i) {
        try {
            return i < f.length ? Double.parseDouble(f[i].trim()) : 0;
        } catch (NumberFormatException e) {
            return 0;
        }
    }

    /** Why the engine stopped, in plain words, from its exit code. */
    static String exitReason(int code, boolean ready) {
        if (code == 132 || code == 4) {
            return "This phone's processor can't run this engine build.";
        }
        if (code == 137 || code == 9) {
            return "Android closed the model because the phone ran short of memory. Close other apps or pick a smaller model.";
        }
        if (code == 139 || code == 11 || code == 134 || code == 6) {
            return ready ? "The model engine crashed." : "The model engine crashed while loading the file.";
        }
        return ready ? "The model engine stopped." : "The model could not be loaded.";
    }
    /** The reply without the model's thinking (Qwen3 writes it between think tags). */
    static String visibleReply(String raw) {
        String s = raw;
        int open = s.indexOf("<think>");
        while (open >= 0) {
            int close = s.indexOf("</think>", open);
            if (close < 0) {
                String before = s.substring(0, open).trim();
                return before.isEmpty() ? "Thinking…" : before;
            }
            s = s.substring(0, open) + s.substring(close + "</think>".length());
            open = s.indexOf("<think>");
        }
        s = s.trim();
        return s.isEmpty() ? "…" : s;
    }

}
