package app.dofit;

import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpHandler;
import com.sun.net.httpserver.HttpServer;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;

/** Plain-JVM tests for the app's logic (no Android needed). Run by tools/test.sh.
 *  Args: <tiny.gguf> <engine program> [emulator...] */
public class Tests {
    static int failures = 0;

    static void check(boolean ok, String what) {
        System.out.println((ok ? "ok   " : "FAIL ") + what);
        if (!ok) {
            failures++;
        }
    }

    public static void main(String[] args) throws Exception {
        String tiny = args[0];
        List<String> engineCmd = new ArrayList<String>(Arrays.asList(args).subList(1, args.length));

        json();
        gguf(tiny);
        phone();
        planner();
        cpuLimit();
        hub();
        download(tiny);
        visible();
        markdown();
        engine(tiny, engineCmd);
        if (System.getProperty("qwen4") != null) {
            check(engineLoads(System.getProperty("qwen4"), engineCmd), "engine loads a model with Qwen4's tokenizer");
        }

        System.out.println(failures == 0 ? "all tests passed" : failures + " test(s) failed");
        System.exit(failures == 0 ? 0 : 1);
    }

    static void json() {
        Object o = Json.parse("{\"a\": [1, 2.5, \"x\\n\\u00e9\"], \"b\": {\"c\": true, \"d\": null}}");
        check(Json.num(Json.arr(Json.obj(o).get("a")).get(0), 0) == 1, "json numbers");
        check("x\n\u00e9".equals(Json.arr(Json.obj(o).get("a")).get(2)), "json string escapes");
        check(Boolean.TRUE.equals(Json.obj(Json.obj(o).get("b")).get("c")), "json nested object");
    }

    static void gguf(String tiny) throws IOException {
        FileInputStream in = new FileInputStream(tiny);
        Gguf g = Gguf.read(in);
        in.close();
        check(g.arch.equals("llama") && g.layers == 2 && g.embd == 64 && g.heads == 4, "gguf header fields");
        // 2 layers x 4 KV heads x (16 + 16) x 2 bytes
        check(g.kvBytesPerToken() == 512, "gguf KV bytes per token = " + g.kvBytesPerToken());
        check(g.ctxTrain == 2048, "gguf context length");
    }

    static File fakePhone(String cpuinfo, long[] freqs, long memTotalKb, long memAvailKb) throws IOException {
        File root = Files.createTempDirectory("phone").toFile();
        new File(root, "proc").mkdirs();
        write(new File(root, "proc/cpuinfo"), cpuinfo);
        write(new File(root, "proc/meminfo"), "MemTotal: " + memTotalKb + " kB\nMemAvailable: " + memAvailKb + " kB\n");
        for (int i = 0; i < freqs.length; i++) {
            File d = new File(root, "sys/devices/system/cpu/cpu" + i + "/cpufreq");
            d.mkdirs();
            write(new File(d, "cpuinfo_max_freq"), freqs[i] + "\n");
        }
        return root;
    }

    static void write(File f, String s) throws IOException {
        FileOutputStream o = new FileOutputStream(f);
        o.write(s.getBytes("UTF-8"));
        o.close();
    }

    /** /proc/cpuinfo of a Snapdragon 8 Gen 2 style chip: X3, 2 x A715, 2 x A710, 3 x A510. */
    static String sd8g2() {
        int[] parts = {0xd46, 0xd46, 0xd46, 0xd47, 0xd47, 0xd4d, 0xd4d, 0xd4e};
        StringBuilder b = new StringBuilder();
        for (int i = 0; i < 8; i++) {
            b.append("processor\t: ").append(i).append('\n')
                    .append("Features\t: fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp asimddp i8mm bf16")
                    .append(i == 7 ? " sve2" : "").append('\n')
                    .append("CPU implementer\t: 0x41\n")
                    .append("CPU part\t: 0x").append(Integer.toHexString(parts[i])).append("\n\n");
        }
        return b.toString();
    }

    static void phone() throws IOException {
        File r = fakePhone(sd8g2(), new long[] {2016000, 2016000, 2016000, 2803200, 2803200, 2803200, 2803200, 3187200},
                12L * 1024 * 1024, 5L * 1024 * 1024);
        PhoneSpec p = PhoneSpec.detect(r.getPath());
        check(p.bigCores == 5 && p.littleCores == 3, "big/little cores from CPU parts: " + p.bigCores + "/" + p.littleCores);
        check(p.threads() == 5, "threads = big cores");
        check(p.i8mm() && p.dotprod() && p.fp16() && !p.has("sve2"), "features common to all cores");
        check(p.engineVariants().get(0).equals("v86"), "newest engine build picked");
        check(p.ramTotal == 12L << 30, "MemTotal read");
        // 55% of 12 GiB = 6.6 GiB, minus max(1.5 GiB, 12%) = 1.5 GiB
        long want = (long) (12L * PhoneSpec.GiB * 0.55) - (long) (12L * PhoneSpec.GiB * 0.12 > 1.5 * PhoneSpec.GiB
                ? 12L * PhoneSpec.GiB * 0.12 : 1.5 * PhoneSpec.GiB);
        check(p.modelBudget() == want, "model budget like dofit's phone planning");

        // an older phone: A53 cores only, no dot product, no CPU parts -> clock decides
        String old = "processor\t: 0\nFeatures\t: fp asimd\nprocessor\t: 1\nFeatures\t: fp asimd\nHardware\t: Qualcomm MSM8953\n";
        File r2 = fakePhone(old, new long[] {2016000, 2016000}, 3L * 1024 * 1024, 1L * 1024 * 1024);
        PhoneSpec q = PhoneSpec.detect(r2.getPath());
        check(q.engineVariants().size() == 1 && q.engineVariants().get(0).equals("v8"), "basic engine for old CPUs");
        check(q.bigCores == 2 && q.littleCores == 0, "equal clocks: all cores big");
        check(q.chip.equals("Qualcomm MSM8953"), "chip from Hardware line");
        check(PhoneSpec.chipName("SM8650", "QTI", "").equals("Snapdragon 8 Gen 3 (SM8650)"), "Snapdragon name");
        check(PhoneSpec.chipName("Tensor G3", "Google", "").equals("Google Tensor G3"), "other chip names");
    }

    static PhoneSpec phoneWith(double ramGb, double freeGb, boolean modern) {
        PhoneSpec p = new PhoneSpec();
        p.ramTotal = (long) (ramGb * PhoneSpec.GiB);
        p.ramFreeNow = (long) (freeGb * PhoneSpec.GiB);
        p.bigCores = 6;
        p.topFreqKHz = modern ? 3200000 : 2000000;
        if (modern) {
            p.features.addAll(Arrays.asList("asimddp", "asimdhp", "i8mm"));
        }
        return p;
    }

    static void planner() {
        List<Hub.Model> s = Hub.suggested();
        PhoneSpec eight = phoneWith(8, 3, true);
        Planner.Plan small = Planner.plan(eight, s.get(3).size, s.get(3).kvPerToken, s.get(3).ctxTrain, 0);
        check(small.fit == Planner.Fit.GOOD && small.ctx == 4096, "Qwen3 1.7B fits well on 8 GB: " + small.fitLabel());
        Planner.Plan big = Planner.plan(phoneWith(4, 1.2, false), s.get(5).size, s.get(5).kvPerToken, s.get(5).ctxTrain, 0);
        check(big.fit == Planner.Fit.NO, "Qwen3 4B does not fit a 4 GB phone: " + big.fitLabel());
        check(big.note.startsWith("Too big for this phone: it needs about ") && big.note.endsWith("so it will not load."),
                "too big: the note says how much memory it needs: " + big.note);
        Planner.Plan mid = Planner.plan(phoneWith(6, 2, false), s.get(4).size, s.get(4).kvPerToken, s.get(4).ctxTrain, 0);
        check(mid.ctx < 4096 || mid.fit != Planner.Fit.GOOD, "Llama 3B on 6 GB is not an easy fit: " + mid.fitLabel() + " ctx " + mid.ctx);
        check(small.tokLow < small.tokS && small.tokS < small.tokHigh && !small.measured, "guessed speed range");
        double bw = Planner.bandwidthFrom(20, s.get(3).size, s.get(3).kvPerToken, 500);
        Planner.Plan m = Planner.plan(eight, s.get(3).size, s.get(3).kvPerToken, s.get(3).ctxTrain, bw);
        check(m.measured && Math.abs(m.tokS - 20) < 3, "measured speed carried into estimates: " + m.tokS);
        // every suggested model has a plausible size and KV
        boolean sane = true;
        for (Hub.Model x : s) {
            sane &= x.size > 300e6 && x.size < 3e9 && x.kvPerToken > 0 && x.file.endsWith(".gguf");
        }
        check(sane, "suggested models look complete");
    }

    /** A phone whose worker threads may use `now` cores, and `lifted` through taskset (0: refused). */
    static CpuLimit limit(int want, final String now, final String lifted) {
        return CpuLimit.find(want, 8, new CpuLimit.Runner() {
            public String run(List<String> c) {
                String list = c.get(0).endsWith("taskset") ? lifted : now;
                return list == null ? "" : "Name:\tcat\nCpus_allowed:\tff\nCpus_allowed_list:\t" + list + "\n";
            }
        });
    }

    static void cpuLimit() {
        check(CpuLimit.allowed("Cpus_allowed_list:\t0-3,6\n") == 5 && CpuLimit.allowed("x") == 0, "allowed cores read");
        CpuLimit c = limit(6, "0-7", null);
        check(c.prefix.isEmpty() && c.threads == 6, "no limit: nothing changes");
        c = limit(6, "4-6", "0-7");
        check(c.prefix.equals(Arrays.asList("/system/bin/taskset", "ff")) && c.threads == 6, "3-core limit lifted");
        c = limit(6, "4-6", null);
        check(c.prefix.isEmpty() && c.threads == 3, "limit stays: one thread per allowed core");
        c = limit(6, null, null);
        check(c.prefix.isEmpty() && c.threads == 6, "unknown limit: nothing changes");
        PhoneSpec p = new PhoneSpec();
        p.bigCores = 8;
        check(p.threads() == 6, "at most 6 threads");
    }

    static void hub() {
        String tree = "[{\"type\":\"file\",\"path\":\"README.md\",\"size\":100},"
                + "{\"type\":\"file\",\"path\":\"Qwen3-1.7B-Q4_K_M.gguf\",\"size\":134,\"lfs\":{\"size\":1107409472}},"
                + "{\"type\":\"file\",\"path\":\"mmproj-F16.gguf\",\"size\":5},"
                + "{\"type\":\"file\",\"path\":\"BF16/big-00001-of-00002.gguf\",\"size\":5},"
                + "{\"type\":\"directory\",\"path\":\"BF16\"}]";
        List<Hub.Model> f = Hub.parseFiles("unsloth/Qwen3-1.7B-GGUF", tree);
        check(f.size() == 1 && f.get(0).size == 1107409472L && f.get(0).title.equals("Qwen3-1.7B-Q4_K_M"),
                "file list keeps single-file GGUF models with LFS sizes");
        check(f.get(0).url().equals("https://huggingface.co/unsloth/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q4_K_M.gguf?download=true"),
                "download address");
        // as in unsloth/Qwen4-35B-A3B-GGUF: the full models are split, only helper files are single
        String helpers = "[{\"type\":\"file\",\"path\":\"MTP/mtp-Qwen4-35B-A3B-BF16.gguf\",\"size\":5},"
                + "{\"type\":\"file\",\"path\":\"MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf\",\"size\":5},"
                + "{\"type\":\"file\",\"path\":\"Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf\",\"size\":5}]";
        check(Hub.parseFiles("a/b", helpers).isEmpty(), "helper files are not offered as chat models");
        check(Hub.isHelper("mtp-qwen4-35b-a3b-bf16.gguf") && !Hub.isHelper("qwen4-35b-a3b-q4_k_m.gguf"),
                "an imported MTP file is recognised as a helper file");
        check(Hub.parseFiles("a/b", "[{\"type\":\"file\",\"path\":\"Qwen3.6-35B-A3B-MTP-UD-IQ4_NL.gguf\",\"size\":5}]")
                .size() == 1, "a full model with MTP in its name is kept");
        check(Hub.parseSearch("[{\"id\":\"a/b-GGUF\"},{\"id\":\"c/d\"}]").size() == 2, "search results");
        check(Hub.encodePath("dir/a b+c.gguf").equals("dir/a%20b%2Bc.gguf"), "path encoding");
    }

    /** Resumable download against a local server that honours Range and drops the first try. */
    static void download(String tiny) throws Exception {
        final byte[] data = Files.readAllBytes(new File(tiny).toPath());
        final AtomicInteger requests = new AtomicInteger();
        HttpServer srv = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        srv.createContext("/m.gguf", new HttpHandler() {
            public void handle(HttpExchange ex) throws IOException {
                int n = requests.incrementAndGet();
                String range = ex.getRequestHeaders().getFirst("Range");
                int start = 0;
                if (range != null && range.startsWith("bytes=")) {
                    start = Integer.parseInt(range.substring(6, range.indexOf('-')));
                }
                int len = data.length - start;
                ex.getResponseHeaders().add("Content-Length", String.valueOf(len));
                ex.sendResponseHeaders(start > 0 ? 206 : 200, len);
                OutputStream o = ex.getResponseBody();
                // first request: send a third of the file, then drop the connection
                int send = n == 1 ? len / 3 : len;
                try {
                    o.write(data, start, send);
                    o.flush();
                } finally {
                    if (n == 1) {
                        ex.getHttpContext().getServer();
                        ex.close();
                    } else {
                        o.close();
                    }
                }
            }
        });
        srv.start();
        String url = "http://127.0.0.1:" + srv.getAddress().getPort() + "/m.gguf";
        File dir = Files.createTempDirectory("dl").toFile();
        File dest = new File(dir, "m.gguf");
        boolean firstFailed = false;
        try {
            Hub.download(url, dest, data.length, new AtomicBoolean(false), null);
        } catch (IOException e) {
            firstFailed = true;
        }
        long partial = new File(dest.getPath() + ".part").length();
        Hub.download(url, dest, data.length, new AtomicBoolean(false), null);
        srv.stop(0);
        check(firstFailed && partial > 0 && partial < data.length, "interrupted download keeps its part (" + partial + " bytes)");
        check(dest.length() == data.length && Arrays.equals(Files.readAllBytes(dest.toPath()), data),
                "resumed download is complete and identical");
    }

    static void visible() {
        check(Engine.visibleReply("<think>\nhmm</think>\n\nHello!").equals("Hello!"), "thinking hidden");
        check(Engine.visibleReply("<think>\nstill going").equals("Thinking…"), "thinking in progress");
        check(Engine.unescape(Engine.escape("a\\b\nc\r")).equals("a\\b\nc\r"), "line escaping round trip");
    }

    static void markdown() {
        List<Markdown.Part> p = Markdown.parse("Here:\n```python\ndef f():\n    return 1\n```\nDone, use `f()` **now**.");
        check(p.size() == 7, "markdown parts");
        check(p.get(0).kind == Markdown.TEXT && p.get(0).text.equals("Here:\n"), "markdown text before code");
        check(p.get(1).kind == Markdown.CODE_BLOCK && p.get(1).lang.equals("python")
                && p.get(1).text.equals("def f():\n    return 1"), "markdown code block without fences, indent kept");
        check(p.get(2).text.equals("Done, use ") && p.get(3).kind == Markdown.CODE && p.get(3).text.equals("f()"),
                "markdown inline code");
        check(p.get(5).kind == Markdown.BOLD && p.get(5).text.equals("now"), "markdown bold");
        List<Markdown.Part> w = Markdown.parse("```js\nlet a = 1;\nlet b");
        check(w.size() == 1 && w.get(0).kind == Markdown.CODE_BLOCK && w.get(0).text.equals("let a = 1;\nlet b"),
                "markdown code block still being written");
        List<Markdown.Part> plain = Markdown.parse("2 * 3 = 6, and a*b");
        check(plain.size() == 1 && plain.get(0).kind == Markdown.TEXT, "markdown plain text untouched");
        check(Markdown.parse("```\n```").get(0).text.isEmpty(), "markdown empty code block");
        List<Markdown.Part> blocks = Markdown.codeBlocks("a\n```python\nx = 1\n```\nb\n```\n```\n```sh\nls\n```");
        check(blocks.size() == 2 && blocks.get(1).text.equals("ls"), "copy buttons only for code blocks with code");
        check(Markdown.copyLabel(blocks.get(0), 0, 2).equals("Copy python code 1")
                && Markdown.copyLabel(Markdown.parse("```\nx\n```").get(0), 0, 1).equals("Copy code"), "copy button labels");

        markdownShown();
    }

    /** Stands in for a reply's bubble: the text and its styles, as Markdown.Live edits them. */
    static final class FakeBubble implements Markdown.Target {
        final StringBuilder text = new StringBuilder();
        final List<int[]> spans = new ArrayList<int[]>();     // style, start, end
        boolean bad;

        public void replace(int start, int end, CharSequence s) {
            bad |= start < 0 || start > end || end > text.length();
            text.replace(start, end, s.toString());
            for (int[] sp : spans) {
                bad |= sp[1] >= start;                      // Live removes these first
                if (sp[2] >= start) {                       // a style at the end grows with the text,
                    sp[2] = start + s.length();             // as in the app's bubble
                }
            }
        }

        public Object add(int style, int start, int end) {
            int[] sp = {style, start, end};
            bad |= start >= end || end > text.length();
            spans.add(sp);
            return sp;
        }

        public void move(Object made, int start, int end) {
            int[] sp = (int[]) made;
            bad |= !spans.contains(sp) || start >= end || end > text.length();
            sp[1] = start;
            sp[2] = end;
        }

        public void remove(Object made) {
            bad |= !spans.remove(made);
        }

        /** True when it shows exactly what render() shows for the whole reply. */
        boolean shows(String reply) {
            StringBuilder want = new StringBuilder();
            List<Markdown.Span> wantSpans = new ArrayList<Markdown.Span>();
            Markdown.render(reply, want, wantSpans);
            if (bad || !want.toString().equals(text.toString()) || wantSpans.size() != spans.size()) {
                return false;
            }
            List<String> a = new ArrayList<String>(), b = new ArrayList<String>();
            for (Markdown.Span w : wantSpans) {
                a.add(w.style + ":" + w.start + "-" + w.end);
            }
            for (int[] sp : spans) {
                b.add(sp[0] + ":" + sp[1] + "-" + sp[2]);
            }
            java.util.Collections.sort(a);
            java.util.Collections.sort(b);
            return a.equals(b);
        }
    }

    /** Streams a reply in random pieces through Markdown.Live; true when the bubble showed the
     *  same as a full render after every piece. */
    static boolean streamsLikeFullRender(String raw, java.util.Random r, Markdown.Live[] keep) {
        FakeBubble f = new FakeBubble();
        Markdown.Live live = new Markdown.Live(f);
        for (int i = 0; i < raw.length(); ) {
            i = Math.min(raw.length(), i + 1 + r.nextInt(6));
            String shown = Engine.visibleReply(raw.substring(0, i));
            live.update(shown);
            if (!f.shows(shown)) {
                System.out.println("  differs after " + i + " chars of: " + raw.replace("\n", "\\n"));
                return false;
            }
        }
        if (keep != null) {
            keep[0] = live;
        }
        return true;
    }

    static void markdownShown() {
        StringBuilder b = new StringBuilder();
        List<Markdown.Span> sp = new ArrayList<Markdown.Span>();
        Markdown.render("Here:\n```python\ndef f():\n    return 1\n```\nDone, use `f()` **now**.\n", b, sp);
        check(b.toString().equals("Here:\npython\ndef f():\n    return 1\nDone, use f() now.") && sp.size() == 4
                && sp.get(0).style == Markdown.S_LANG && sp.get(1).style == Markdown.S_BLOCK
                && b.substring(sp.get(1).start, sp.get(1).end).equals("def f():\n    return 1")
                && b.substring(sp.get(2).start, sp.get(2).end).equals("f()") && sp.get(3).style == Markdown.S_BOLD,
                "shown reply: fences and marks hidden, styles where they belong, no newline at the end");

        java.util.Random r = new java.util.Random(7);
        String[] replies = {
            "Here:\n```python\ndef f():\n    return 1\n```\nDone, use `f()` **now**.",
            "<think>\nplan it\n</think>\n\nAnswer with **bold** and `x`:\n```py\na = 1  \n\n\nb   \n\n```\nend\n",
            "Steps:\n\n1. **Open** the file\n2. Run `ls -la`\n\n```sh\nls\n```\n```\n```\n  ```js\nlet a;\n  ```\nafter",
            "``` \n```\n```sh\n\n```\nok **a** **b** `c` **unclosed and `open",
            "line one\r\nline two\r\n```c\r\nint x;\r\n```\r\ndone",
            "text\n```py\nnever closed\n\n  indented\n",
        };
        boolean all = true;
        for (String s : replies) {
            all &= streamsLikeFullRender(s, r, null);
        }
        check(all, "growing reply shown like a full render after every token (examples)");

        String[] bits = {"a", "b", " ", "\n", "\n", "```", "`", "**", "py", "\n```\n", "  ", "*", "<think>", "</think>"};
        all = true;
        for (int n = 0; n < 300 && all; n++) {
            StringBuilder s = new StringBuilder();
            for (int i = 0, len = 5 + r.nextInt(60); i < len; i++) {
                s.append(bits[r.nextInt(bits.length)]);
            }
            all = streamsLikeFullRender(s.toString(), r, null);
        }
        check(all, "growing reply shown like a full render after every token (300 random replies)");

        // a long answer: each token should cost about its own size, not the whole answer's
        StringBuilder longReply = new StringBuilder();
        for (int i = 0; i < 40; i++) {
            longReply.append("Paragraph ").append(i).append(" explains **one idea** with `code` in it.\n\n");
            longReply.append("```python\n");
            for (int j = 0; j < 12; j++) {
                longReply.append("def step_").append(i).append('_').append(j).append("(x):\n    return x * ").append(j).append('\n');
            }
            longReply.append("```\n\n");
        }
        Markdown.Live[] live = new Markdown.Live[1];
        boolean same = streamsLikeFullRender(longReply.toString(), new java.util.Random(1), live);
        StringBuilder full = new StringBuilder();
        Markdown.render(longReply.toString(), full, new ArrayList<Markdown.Span>());
        long before = 0;        // what the old screen laid out: the whole answer on each token
        java.util.Random r2 = new java.util.Random(1);
        for (int i = 0; i < longReply.length(); ) {
            i = Math.min(longReply.length(), i + 1 + r2.nextInt(6));
            StringBuilder t = new StringBuilder();
            Markdown.render(Engine.visibleReply(longReply.substring(0, i)), t, new ArrayList<Markdown.Span>());
            before += t.length();
        }
        long given = same ? live[0].given : -1;
        check(same && given < 2 * full.length(), "long answer: " + given
                + " characters laid out in all instead of " + before + " (answer: " + full.length() + ")");
    }

    /** True when the engine loads the model (and then quits); prints why when it doesn't. */
    static boolean engineLoads(String gguf, List<String> prefix) throws Exception {
        final CountDownLatch over = new CountDownLatch(1);
        final AtomicBoolean ready = new AtomicBoolean();
        final StringBuilder why = new StringBuilder();
        Engine e = new Engine();
        List<String> cmd = new ArrayList<String>(prefix);
        cmd.addAll(Arrays.asList("-m", gguf, "-c", "512", "-t", "2"));
        e.start(cmd, new Engine.Listener() {
            public void onReady(int nCtx, int threads, long loadMs, String desc) {
                ready.set(true);
                over.countDown();
            }

            public void onToken(String t) {
            }

            public void onDone(Engine.Stats s) {
            }

            public void onInfo(String t) {
            }

            public void onError(String t) {
                why.append(t).append('\n');
            }

            public void onExit(int code, boolean wasReady, String tail) {
                why.append(tail);
                over.countDown();
            }
        });
        over.await(120, TimeUnit.SECONDS);
        e.stop();
        if (!ready.get()) {
            System.out.println("  " + why.toString().trim().replace("\n", "\n  "));
        }
        return ready.get();
    }

    static void engine(String tiny, List<String> prefix) throws Exception {
        final CountDownLatch ready = new CountDownLatch(1);
        final CountDownLatch[] done = {new CountDownLatch(1)};
        final StringBuilder text = new StringBuilder();
        final Engine.Stats[] last = new Engine.Stats[1];
        final CountDownLatch exited = new CountDownLatch(1);
        final int[] exitCode = {-1};
        Engine e = new Engine();
        List<String> cmd = new ArrayList<String>(prefix);
        cmd.addAll(Arrays.asList("-m", tiny, "-c", "1024", "-t", "2"));
        e.start(cmd, new Engine.Listener() {
            public void onReady(int nCtx, int threads, long loadMs, String desc) {
                ready.countDown();
            }

            public void onToken(String t) {
                synchronized (text) {
                    text.append(t);
                }
            }

            public void onDone(Engine.Stats s) {
                last[0] = s;
                done[0].countDown();
            }

            public void onInfo(String t) {
            }

            public void onError(String t) {
                System.out.println("engine error: " + t);
            }

            public void onExit(int code, boolean wasReady, String tail) {
                exitCode[0] = code;
                exited.countDown();
            }
        });
        e.setSystem("You are a test.");
        check(ready.await(120, TimeUnit.SECONDS) && e.isReady(), "engine loads the model");
        e.ask("Hello\nthere");
        Thread.sleep(1500);
        e.stopReply();
        check(done[0].await(120, TimeUnit.SECONDS), "engine stops a reply when asked");
        check(last[0] != null && last[0].stopped && text.length() > 0, "reply streamed before the stop ("
                + (last[0] == null ? 0 : last[0].genTokens) + " tokens)");
        done[0] = new CountDownLatch(1);
        e.reset();
        e.ask("again");
        Thread.sleep(800);
        e.stopReply();
        check(done[0].await(120, TimeUnit.SECONDS), "engine answers again after a reset");
        e.stop();
        check(exited.await(30, TimeUnit.SECONDS) && exitCode[0] == 0, "engine quits cleanly (code " + exitCode[0] + ")");
    }
}
