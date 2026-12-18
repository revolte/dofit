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
    int layers;
    int ctxTrain;
    int embd;
    int heads;
    int kvHeads;        // the largest per-layer value when the file lists one per layer
    int keyLen;
    int valueLen;
    int slidingWindow;  // 0: no sliding-window layers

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

    private static final Charset UTF8 = Charset.forName("UTF-8");

    static Gguf read(InputStream raw) throws IOException {
        Reader r = new Reader(new BufferedInputStream(raw, 1 << 16));
        byte[] magic = new byte[4];
        r.in.readFully(magic);
        if (magic[0] != 'G' || magic[1] != 'G' || magic[2] != 'U' || magic[3] != 'F') {
            throw new IOException("not a GGUF file");
        }
        int version = r.u32();
        if (version < 2) {
            throw new IOException("GGUF version " + version + " is too old");
        }
        r.u64();                 // tensor count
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
        String a = g.arch + ".";
        g.layers = n(kv.get(a + "block_count"));
        g.ctxTrain = n(kv.get(a + "context_length"));
        g.embd = n(kv.get(a + "embedding_length"));
        g.heads = n(kv.get(a + "attention.head_count"));
        g.kvHeads = n(kv.get(a + "attention.head_count_kv"));
        g.keyLen = n(kv.get(a + "attention.key_length"));
        g.valueLen = n(kv.get(a + "attention.value_length"));
        g.slidingWindow = n(kv.get(a + "attention.sliding_window"));
        return g;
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
