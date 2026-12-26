package app.dofit;

import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.EOFException;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.Charset;
import java.util.HashMap;
import java.util.Map;

/** Reads the metadata at the start of a GGUF file: enough to size the conversation memory
 *  (KV cache) the way Dofit's planner does. Works on a local file or the first megabytes of
 *  a download. */
final class Gguf {
    String arch = "";
    String name = "";
    String type = "";       // general.type: "model", or "adapter" for a LoRA adapter
    boolean adapter;        // a LoRA adapter: only changes to another model, it can't chat alone
    int layers;
    int ctxTrain;
    int embd;
    int heads;
    int kvHeads;        // the largest per-layer value when the file lists one per layer
    int keyLen;
    int valueLen;
    int slidingWindow;  // 0: no sliding-window layers
    // Gemma 3n/4's per-layer lookup table (per_layer_token_embd): each token reads only a few
    // rows of it, so it counts for memory but not for speed. Gemma 4 E2B Q4_K_M: 1.6 of 3.1 GB.
    long tableBytes;        // its size when another tensor follows it
    long tableStart = -1;   // where it starts in the file when it is the last tensor

    static final String TABLE = "per_layer_token_embd.weight";

    /** Bytes of the per-layer lookup table (0: none, or not known from the header). */
    long tableBytes(long fileSize) {
        if (tableBytes > 0) {
            return tableBytes;
        }
        return tableStart > 0 && fileSize > tableStart ? fileSize - tableStart : 0;
    }

    /** Bytes of f16 KV cache per token of conversation, or 0 when unknown. */
    long kvBytesPerToken() {
        if (layers <= 0) {
            return 0;
        }
        int hd = heads > 0 ? embd / heads : 0;
        int k = keyLen > 0 ? keyLen : hd;
        int v = valueLen > 0 ? valueLen : hd;
        int kvh = kvHeads > 0 ? kvHeads : heads;
        return (long) layers * kvh * (k + v) * 2L;
    }

    static final String ADAPTER = "This file is a LoRA adapter, not a whole model: it only holds changes "
            + "made to another model, so it can't chat by itself. Look for the version with the changes "
            + "merged in (a full GGUF of the model), or use the original model.";
    static final String INCOMPLETE = "This file does not hold a whole model's settings, so it can't chat by "
            + "itself. It may be a helper or adapter file; look for the full model file.";

    /** Why this file can't chat by itself ("" when it looks like a whole model). */
    String cannotChat() {
        if (adapter) {
            return ADAPTER;
        }
        if (!arch.isEmpty() && layers == 0 && ctxTrain == 0) {
            return INCOMPLETE;   // llama.cpp needs <arch>.context_length and block_count
        }
        return "";
    }

    /** The same for a file on the phone ("" when it can't be read: let the engine try). */
    static String cannotChat(java.io.File f) {
        try {
            java.io.FileInputStream in = new java.io.FileInputStream(f);
            try {
                return read(in).cannotChat();
            } finally {
                in.close();
            }
        } catch (IOException | RuntimeException e) {
            return "";
        }
    }

    private static final Charset UTF8 = Charset.forName("UTF-8");

    static Gguf read(InputStream raw) throws IOException {
        Counting counted = new Counting(new BufferedInputStream(raw, 1 << 16));
        Reader r = new Reader(counted);
        byte[] magic = new byte[4];
        r.in.readFully(magic);
        if (magic[0] != 'G' || magic[1] != 'G' || magic[2] != 'U' || magic[3] != 'F') {
            throw new IOException("not a GGUF file");
        }
        int version = r.u32();
        if (version < 2) {
            throw new IOException("GGUF version " + version + " is too old");
        }
        long nTensors = r.u64();
        long nkv = r.u64();
        Map<String, Object> kv = new HashMap<String, Object>();
        for (long n = 0; n < nkv; n++) {
            String key = r.str();
            int type = r.u32();
            Object v = r.value(type, key.startsWith("tokenizer."));
            kv.put(key, v);
        }
        Gguf g = new Gguf();
        g.arch = s(kv.get("general.architecture"));
        g.name = s(kv.get("general.name"));
        g.type = s(kv.get("general.type"));
        g.adapter = "adapter".equals(g.type) || kv.containsKey("adapter.type");
        String a = g.arch + ".";
        g.layers = n(kv.get(a + "block_count"));
        g.ctxTrain = n(kv.get(a + "context_length"));
        g.embd = n(kv.get(a + "embedding_length"));
        g.heads = n(kv.get(a + "attention.head_count"));
        g.kvHeads = n(kv.get(a + "attention.head_count_kv"));
        g.keyLen = n(kv.get(a + "attention.key_length"));
        g.valueLen = n(kv.get(a + "attention.value_length"));
        g.slidingWindow = n(kv.get(a + "attention.sliding_window"));
        try {
            readTable(r, counted, g, nTensors, kv.get("general.alignment"));
        } catch (IOException e) {
            g.tableBytes = 0;     // the tensor list was cut off (remote header): plan without it
            g.tableStart = -1;
        }
        return g;
    }

    /** Finds the lookup table in the tensor list: its size is the gap to the next tensor. */
    private static void readTable(Reader r, Counting counted, Gguf g, long nTensors, Object alignment)
            throws IOException {
        long tableOffset = -1;
        java.util.TreeSet<Long> offsets = new java.util.TreeSet<Long>();
        for (long t = 0; t < nTensors; t++) {
            String name = r.str();
            int nd = r.u32();
            if (nd < 0 || nd > 8) {
                throw new IOException("bad tensor");
            }
            for (int d = 0; d < nd; d++) {
                r.u64();
            }
            r.u32();                 // type
            long off = r.u64();
            offsets.add(off);
            if (name.equals(TABLE)) {
                tableOffset = off;
            }
        }
        if (tableOffset < 0) {
            return;
        }
        Long next = offsets.higher(tableOffset);
        if (next != null) {
            g.tableBytes = next - tableOffset;
        } else {
            long align = alignment instanceof Number && ((Number) alignment).longValue() > 0
                    ? ((Number) alignment).longValue() : 32;
            long dataStart = (counted.count + align - 1) / align * align;
            g.tableStart = dataStart + tableOffset;
        }
    }

    private static final class Counting extends java.io.FilterInputStream {
        long count;

        Counting(InputStream in) {
            super(in);
        }

        @Override
        public int read() throws IOException {
            int b = super.read();
            if (b >= 0) {
                count++;
            }
            return b;
        }

        @Override
        public int read(byte[] b, int off, int len) throws IOException {
            int n = super.read(b, off, len);
            if (n > 0) {
                count += n;
            }
            return n;
        }

        @Override
        public long skip(long n) throws IOException {
            long k = super.skip(n);
            if (k > 0) {
                count += k;
            }
            return k;
        }

        @Override
        public boolean markSupported() {
            return false;
        }
    }

    private static String s(Object o) {
        return o instanceof String ? (String) o : "";
    }

    /** A number, or the largest number of an array (per-layer values). */
    private static int n(Object o) {
        if (o instanceof Number) {
            return (int) ((Number) o).longValue();
        }
        if (o instanceof long[]) {
            long m = 0;
            for (long x : (long[]) o) {
                m = Math.max(m, x);
            }
            return (int) m;
        }
        return 0;
    }

    private static final class Reader {
        final DataInputStream in;

        Reader(InputStream s) {
            in = new DataInputStream(s);
        }

        int u32() throws IOException {
            return Integer.reverseBytes(in.readInt());
        }

        long u64() throws IOException {
            return Long.reverseBytes(in.readLong());
        }

        String str() throws IOException {
            long len = u64();
            if (len < 0 || len > (1 << 26)) {
                throw new IOException("bad string length");
            }
            byte[] b = new byte[(int) len];
            in.readFully(b);
            return new String(b, UTF8);
        }

        void skip(long n) throws IOException {
            while (n > 0) {
                long k = in.skip(n);
                if (k <= 0) {
                    if (in.read() < 0) {
                        throw new EOFException();
                    }
                    k = 1;
                }
                n -= k;
            }
        }

        Object value(int type, boolean skipArrays) throws IOException {
            switch (type) {
                case 0: return (long) in.readUnsignedByte();
                case 1: return (long) in.readByte();
                case 2: return (long) (Short.reverseBytes(in.readShort()) & 0xffff);
                case 3: return (long) Short.reverseBytes(in.readShort());
                case 4: return (long) u32() & 0xffffffffL;
                case 5: return (long) u32();
                case 6: return (double) Float.intBitsToFloat(u32());
                case 7: return in.readByte() != 0;
                case 8: return str();
                case 10: return u64();
                case 11: return u64();
                case 12: return Double.longBitsToDouble(u64());
                case 9: {
                    int sub = u32();
                    long count = u64();
                    if (skipArrays || sub == 8 || sub == 9 || count > 4096) {
                        for (long k = 0; k < count; k++) {
                            if (sub == 8) {
                                skip(u64());
                            } else if (sub == 9) {
                                throw new IOException("nested arrays are not supported");
                            } else {
                                skip(size(sub));
                            }
                        }
                        return null;
                    }
                    long[] out = new long[(int) count];
                    for (int k = 0; k < count; k++) {
                        Object v = value(sub, true);
                        out[k] = v instanceof Number ? ((Number) v).longValue() : 0;
                    }
                    return out;
                }
                default:
                    throw new IOException("unknown GGUF value type " + type);
            }
        }

        static int size(int t) throws IOException {
            switch (t) {
                case 0: case 1: case 7: return 1;
                case 2: case 3: return 2;
                case 4: case 5: case 6: return 4;
                case 10: case 11: case 12: return 8;
                default: throw new IOException("unknown GGUF value type " + t);
            }
        }
    }
}
