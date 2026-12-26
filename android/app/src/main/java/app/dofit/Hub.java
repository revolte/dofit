package app.dofit;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.RandomAccessFile;
import java.net.HttpURLConnection;
import java.net.URL;
import java.net.URLEncoder;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.atomic.AtomicBoolean;

/** Hugging Face: the models Dofit suggests for phones, search, file lists, the start of a
 *  GGUF file (for its metadata), and resumable downloads. Pure Java (HttpURLConnection). */
final class Hub {
    static final String HF = "https://huggingface.co";
    static final String AGENT = "Dofit-Android/0.1";

    /** A GGUF file on Hugging Face (or imported), with what the planner needs. */
    static final class Model {
        String title;
        String repo;          // "" for an imported file
        String file;
        long size;
        long kvPerToken;      // 0: unknown until the file header is read
        long tableBytes;      // Gemma 3n/4's per-layer lookup table: memory, but not read per token
        int ctxTrain;
        String blurb = "";
        boolean hybridThinking;   // Qwen3: thinks before answering unless told /no_think
        String license = "";      // from the model card, e.g. "apache-2.0", "gemma", "llama3.2"
        String licenseUrl = "";   // where to read it
        String cannotChat = "";   // why the file can't chat by itself (a LoRA adapter, ...), or ""

        Model(String title, String repo, String file, long size, long kvPerToken, int ctxTrain,
              String blurb, boolean hybridThinking) {
            this.title = title;
            this.repo = repo;
            this.file = file;
            this.size = size;
            this.kvPerToken = kvPerToken;
            this.ctxTrain = ctxTrain;
            this.blurb = blurb;
            this.hybridThinking = hybridThinking;
        }

        String key() {
            return (repo.isEmpty() ? "local" : repo) + "/" + file;
        }

        String url() {
            return HF + "/" + repo + "/resolve/main/" + encodePath(file) + "?download=true";
        }
    }

    /** Small, public (not gated) chat models that suit phones, smallest first. Sizes checked on
     *  Hugging Face in December 2026; KV sizes from each model's architecture. */
    static List<Model> suggested() {
        List<Model> m = new ArrayList<Model>();
        m.add(new Model("Qwen3 0.6B", "Qwen/Qwen3-0.6B-GGUF", "Qwen3-0.6B-Q8_0.gguf",
                639446688L, 114688, 40960, "Tiny and quick; for simple questions.", true));
        m.add(new Model("Gemma 3 1B", "unsloth/gemma-3-1b-it-GGUF", "gemma-3-1b-it-Q4_K_M.gguf",
                806058272L, 26624, 32768, "Google's small model; light on memory.", false));
        m.add(new Model("Llama 3.2 1B", "bartowski/Llama-3.2-1B-Instruct-GGUF",
                "Llama-3.2-1B-Instruct-Q4_K_M.gguf", 807694464L, 32768, 131072,
                "Meta's small model; quick everyday answers.", false));
        m.add(new Model("Qwen3 1.7B", "unsloth/Qwen3-1.7B-GGUF", "Qwen3-1.7B-Q4_K_M.gguf",
                1107409472L, 114688, 40960, "A good balance of speed and quality.", true));
        m.add(new Model("Llama 3.2 3B", "bartowski/Llama-3.2-3B-Instruct-GGUF",
                "Llama-3.2-3B-Instruct-Q4_K_M.gguf", 2019377696L, 114688, 131072,
                "Better answers; needs a phone with 8 GB or more.", false));
        m.add(new Model("Qwen3 4B Instruct", "unsloth/Qwen3-4B-Instruct-2507-GGUF",
                "Qwen3-4B-Instruct-2507-Q4_K_M.gguf", 2497281120L, 147456, 262144,
                "The best answers here; for phones with 12 GB or more.", false));
        Model gemma4 = new Model("Gemma 4 E2B", "unsloth/gemma-4-E2B-it-GGUF", "gemma-4-E2B-it-Q4_K_M.gguf",
                3106738272L, 71680, 131072,
                "Google's newest small model; quicker than its size. For phones with 12 GB or more.", false);
        gemma4.tableBytes = 1614807040L;   // per_layer_token_embd, read a few rows per token
        m.add(gemma4);
        for (Model x : m) {   // from each repo's model card, checked December 2026
            x.license = x.repo.contains("gemma-3") ? "gemma" : x.repo.contains("Llama-3.2") ? "llama3.2" : "apache-2.0";
            x.licenseUrl = licensePage(x.license, HF + "/" + x.repo);
        }
        return m;
    }

    // ---- API --------------------------------------------------------------------------

    /** GGUF model repositories matching a search, most downloaded first. */
    static List<String> search(String query) throws IOException {
        String q = URLEncoder.encode(query.trim(), "UTF-8");
        return parseSearch(getText(HF + "/api/models?search=" + q + "&filter=gguf&sort=downloads&direction=-1&limit=25"));
    }

    static List<String> parseSearch(String body) {
        List<String> out = new ArrayList<String>();
        for (Object o : Json.arr(Json.parse(body))) {
            String id = Json.str(Json.obj(o).get("id"));
            if (id != null) {
                out.add(id);
            }
        }
        return out;
    }

    /** Files that only help a full model (faster replies, quantizing) and cannot chat alone.
     *  Only the start of the name counts: "Qwen3.6-35B-A3B-MTP-Q4.gguf" is a full model. */
    private static boolean isHelper(String lowPath) {
        String file = lowPath.substring(lowPath.lastIndexOf('/') + 1);
        return lowPath.contains("mmproj") || file.startsWith("mtp-") || file.startsWith("dflash-")
                || file.startsWith("draft-") || file.startsWith("imatrix");
    }

    /** The single-file GGUF models in a repository (no helper files, no split files). */
    static List<Model> files(String repo) throws IOException {
        List<Model> out = parseFiles(repo, getText(HF + "/api/models/" + encodePath(repo) + "/tree/main?recursive=true"));
        String[] lic = {"", HF + "/" + repo};
        try {
            lic = parseLicense(repo, getText(HF + "/api/models/" + encodePath(repo)));
        } catch (IOException | RuntimeException e) {
            // shown as "not stated": the files can still be listed
        }
        for (Model m : out) {
            m.license = lic[0];
            m.licenseUrl = lic[1];
        }
        return out;
    }

    // ---- licenses -----------------------------------------------------------------------

    /** Licenses that let anyone use, change and share the model; the others have terms. */
    static boolean openLicense(String name) {
        return java.util.Arrays.asList("apache-2.0", "mit", "bsd-2-clause", "bsd-3-clause", "cc-by-4.0",
                "cc0-1.0", "openrail", "openrail++").contains(name.toLowerCase(Locale.US));
    }

    static String licensePage(String name, String fallback) {
        if (name.equals("gemma")) {
            return "https://ai.google.dev/gemma/terms";
        }
        if (name.matches("llama3\\.[1-3]")) {
            return "https://www.llama.com/llama3_" + name.substring(7) + "/license/";
        }
        if (name.equals("llama3") || name.equals("llama4")) {
            return "https://www.llama.com/" + name + "/license/";
        }
        return fallback;
    }

    /** {license name or "", page to read it} from a model's Hugging Face card (/api/models/REPO). */
    static String[] parseLicense(String repo, String body) {
        String page = HF + "/" + repo;
        Map<String, Object> d = Json.obj(Json.parse(body));
        Map<String, Object> card = d.get("cardData") == null ? new java.util.HashMap<String, Object>()
                : Json.obj(d.get("cardData"));
        String name = Json.str(card.get("license"));
        if (name == null && d.get("tags") != null) {
            for (Object t : Json.arr(d.get("tags"))) {
                String tag = Json.str(t);
                if (tag != null && tag.startsWith("license:")) {
                    name = tag.substring(8);
                    break;
                }
            }
        }
        if ("other".equals(name) && Json.str(card.get("license_name")) != null) {
            name = Json.str(card.get("license_name"));
        }
        name = name == null ? "" : name;
        String link = Json.str(card.get("license_link"));
        if (link == null) {
            link = licensePage(name, page);
        } else if (!link.startsWith("http")) {
            link = page + "/blob/main/" + link.replaceFirst("^\\./", "");
        }
        return new String[] {name, link};
    }

    /** One line for a model card: "License: apache-2.0", or a warning to read the terms. */
    static String licenseLabel(Model m) {
        if (m.repo.isEmpty()) {
            return "";
        }
        if (m.license.isEmpty()) {
            return "License: not known here. Tap to check the model's page before using it.";
        }
        if (openLicense(m.license)) {
            return "License: " + m.license + " (open)";
        }
        String s = "License: " + m.license + ", with its own terms. Tap to read them before using it.";
        return m.license.startsWith("llama") ? s + " Built with Llama." : s;
    }

    static List<Model> parseFiles(String repo, String body) {
        List<Model> out = new ArrayList<Model>();
        for (Object o : Json.arr(Json.parse(body))) {
            Map<String, Object> f = Json.obj(o);
            String path = Json.str(f.get("path"));
            if (path == null || !"file".equals(Json.str(f.get("type")))) {
                continue;
            }
            String low = path.toLowerCase(Locale.US);
            if (!low.endsWith(".gguf") || isHelper(low) || low.matches(".*-\\d{5}-of-\\d{5}\\.gguf")) {
                continue;
            }
            long size = Json.num(f.get("size"), 0);
            Object lfs = f.get("lfs");
            if (lfs != null) {
                size = Json.num(Json.obj(lfs).get("size"), size);
            }
            String name = path.substring(path.lastIndexOf('/') + 1).replaceAll("(?i)\\.gguf$", "");
            out.add(new Model(name, repo, path, size, 0, 0, "", false));
        }
        return out;
    }

    /** Reads the metadata from the first megabytes of a GGUF file on Hugging Face. */
    static Gguf remoteMeta(Model m) throws IOException {
        HttpURLConnection c = open(m.url(), "bytes=0-33554431");
        try {
            InputStream in = c.getInputStream();
            try {
                return Gguf.read(in);
            } finally {
                in.close();
            }
        } finally {
            c.disconnect();
        }
    }

    // ---- download ---------------------------------------------------------------------

    interface Progress {
        void update(long done, long total);
    }

    /** Downloads url to dest, resuming from dest + ".part". Returns normally when complete. */
    static void download(String url, File dest, long expected, AtomicBoolean cancel, Progress progress)
            throws IOException {
        File part = new File(dest.getPath() + ".part");
        long have = part.exists() ? part.length() : 0;
        if (expected > 0 && have > expected) {
            part.delete();
            have = 0;
        }
        HttpURLConnection c = open(url, have > 0 ? "bytes=" + have + "-" : null);
        try {
            int code = c.getResponseCode();
            long total;
            if (code == 416 && expected > 0 && have == expected) {
                total = expected;
            } else if (code == 206) {
                long len = contentLength(c);
                total = len >= 0 ? have + len : expected;
            } else if (code == 200) {
                have = 0;            // the server ignored the range: start over
                long len = contentLength(c);
                total = len >= 0 ? len : expected;
            } else {
                throw new IOException(httpMessage(code));
            }
            if (have < total) {
                RandomAccessFile out = new RandomAccessFile(part, "rw");
                InputStream in = c.getInputStream();
                try {
                    out.setLength(have);
                    out.seek(have);
                    byte[] buf = new byte[1 << 17];
                    long last = 0;
                    int n;
                    while ((n = in.read(buf)) > 0) {
                        if (cancel != null && cancel.get()) {
                            throw new IOException("cancelled");
                        }
                        out.write(buf, 0, n);
                        have += n;
                        long now = System.currentTimeMillis();
                        if (progress != null && now - last > 250) {
                            last = now;
                            progress.update(have, total);
                        }
                    }
                } finally {
                    in.close();
                    out.close();
                }
            }
            if (total > 0 && have < total) {
                throw new IOException("the download stopped early; try again to continue it");
            }
            if (progress != null) {
                progress.update(have, total);
            }
            if (!isGguf(part)) {
                part.delete();
                throw new IOException("the downloaded file is not a GGUF model");
            }
            if (dest.exists()) {
                dest.delete();
            }
            if (!part.renameTo(dest)) {
                throw new IOException("could not save the model file");
            }
        } finally {
            c.disconnect();
        }
    }

    static boolean isGguf(File f) {
        byte[] b = new byte[4];
        try {
            RandomAccessFile r = new RandomAccessFile(f, "r");
            try {
                r.readFully(b);
            } finally {
                r.close();
            }
        } catch (IOException e) {
            return false;
        }
        return b[0] == 'G' && b[1] == 'G' && b[2] == 'U' && b[3] == 'F';
    }

    // ---- HTTP helpers -----------------------------------------------------------------

    static String httpMessage(int code) {
        if (code == 401 || code == 403) {
            return "Hugging Face wants a sign-in for this model (it is gated), so Dofit can't download it";
        }
        if (code == 404) {
            return "Hugging Face no longer has this file";
        }
        if (code == 429) {
            return "Hugging Face is limiting downloads right now; try again in a few minutes";
        }
        return "Hugging Face answered with error " + code;
    }

    private static long contentLength(HttpURLConnection c) {
        String v = c.getHeaderField("Content-Length");
        try {
            return v == null ? -1 : Long.parseLong(v.trim());
        } catch (NumberFormatException e) {
            return -1;
        }
    }

    /** Opens a GET, following redirects by hand so the Range header survives them. */
    static HttpURLConnection open(String url, String range) throws IOException {
        for (int hops = 0; hops < 10; hops++) {
            HttpURLConnection c = (HttpURLConnection) new URL(url).openConnection();
            c.setInstanceFollowRedirects(false);
            c.setConnectTimeout(20000);
            c.setReadTimeout(60000);
            c.setRequestProperty("User-Agent", AGENT);
            if (range != null) {
                c.setRequestProperty("Range", range);
            }
            int code = c.getResponseCode();
            if (code >= 300 && code < 400 && c.getHeaderField("Location") != null) {
                String loc = c.getHeaderField("Location");
                c.disconnect();
                url = new URL(new URL(url), loc).toString();
                if (!url.startsWith("https://")) {
                    throw new IOException("refused a redirect to a non-HTTPS address");
                }
                continue;
            }
            return c;
        }
        throw new IOException("too many redirects");
    }

    static String getText(String url) throws IOException {
        HttpURLConnection c = open(url, null);
        try {
            int code = c.getResponseCode();
            if (code != 200) {
                throw new IOException(httpMessage(code));
            }
            InputStream in = c.getInputStream();
            ByteArrayOutputStream b = new ByteArrayOutputStream();
            try {
                byte[] buf = new byte[1 << 15];
                int n;
                while ((n = in.read(buf)) > 0) {
                    b.write(buf, 0, n);
                }
            } finally {
                in.close();
            }
            return b.toString("UTF-8");
        } finally {
            c.disconnect();
        }
    }

    static String encodePath(String p) {
        StringBuilder b = new StringBuilder();
        for (String seg : p.split("/", -1)) {
            if (b.length() > 0) {
                b.append('/');
            }
            try {
                b.append(URLEncoder.encode(seg, "UTF-8").replace("+", "%20"));
            } catch (java.io.UnsupportedEncodingException e) {
                b.append(seg);
            }
        }
        return b.toString();
    }

    /** Copies a stream (an imported file) to dest, with progress. */
    static void copy(InputStream in, File dest, long total, Progress progress) throws IOException {
        File part = new File(dest.getPath() + ".part");
        FileOutputStream out = new FileOutputStream(part);
        long done = 0, last = 0;
        try {
            byte[] buf = new byte[1 << 17];
            int n;
            while ((n = in.read(buf)) > 0) {
                out.write(buf, 0, n);
                done += n;
                long now = System.currentTimeMillis();
                if (progress != null && now - last > 250) {
                    last = now;
                    progress.update(done, total);
                }
            }
        } finally {
            out.close();
            in.close();
        }
        if (!isGguf(part)) {
            part.delete();
            throw new IOException("that file is not a GGUF model");
        }
        dest.delete();
        if (!part.renameTo(dest)) {
            throw new IOException("could not save the model file");
        }
    }
}
