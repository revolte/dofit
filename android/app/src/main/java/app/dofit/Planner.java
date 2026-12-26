package app.dofit;

import java.util.Locale;

/** Does a model fit this phone, with how much conversation memory, and how fast will it
 *  answer? A phone version of Dofit's planner: the whole model runs on the CPU (the GPU shares
 *  the same memory), so the questions are RAM and memory speed. */
final class Planner {
    static final long MiB = 1L << 20;
    static final long OVERHEAD = 300 * MiB;     // llama.cpp work buffers and the engine itself
    static final int[] CONTEXTS = {4096, 2048, 1024};
    // Before any chat has measured this phone, the guess may be this far off either way.
    static final double GUESS_LOW = 0.6, GUESS_HIGH = 1.4;
    static final double MEASURED_LOW = 0.85, MEASURED_HIGH = 1.1;

    enum Fit { GOOD, OK, TIGHT, NO }

    static final class Plan {
        Fit fit;
        int ctx;
        long need;            // bytes of RAM while chatting
        double tokS, tokLow, tokHigh;
        boolean measured;
        String note = "";

        String fitLabel() {
            switch (fit) {
                case GOOD: return "Fits well";
                case OK: return "Fits";
                case TIGHT: return "Tight";
                default: return "Too big";
            }
        }

        String speedLabel() {
            if (fit == Fit.NO) {
                return "";
            }
            if (measured) {
                return String.format(Locale.US, "about %.1f tok/s (measured on this phone)", tokS);
            }
            return String.format(Locale.US, "about %.0f to %.0f tok/s (a guess until your first chat)",
                    tokLow, Math.max(tokHigh, tokLow + 1));
        }
    }

    /** @param fileSize   GGUF file size in bytes
     *  @param kvPerToken KV cache bytes per token (0: unknown, estimated from the size)
     *  @param ctxTrain   the model's longest context (0: unknown)
     *  @param measuredBw bytes/s measured in earlier chats on this phone (0: none yet) */
    static Plan plan(PhoneSpec phone, long fileSize, long kvPerToken, int ctxTrain, double measuredBw) {
        return plan(phone, fileSize, kvPerToken, ctxTrain, measuredBw, 0);
    }

    /** @param tableBytes a lookup table inside the file (Gemma 4's per-layer embeddings): it
     *                    needs memory, but each token reads only a few rows of it */
    static Plan plan(PhoneSpec phone, long fileSize, long kvPerToken, int ctxTrain, double measuredBw,
                     long tableBytes) {
        if (kvPerToken <= 0) {
            kvPerToken = Math.max(16 * 1024, fileSize / 10000);   // a rough stand-in
        }
        long budget = phone.modelBudget();
        Plan p = new Plan();
        p.ctx = 0;
        for (int c : CONTEXTS) {
            int ctx = ctxTrain > 0 ? Math.min(c, ctxTrain) : c;
            long need = fileSize + kvPerToken * ctx + OVERHEAD;
            if (need <= budget) {
                p.ctx = ctx;
                p.need = need;
                break;
            }
        }
        if (p.ctx == 0) {
            int ctx = ctxTrain > 0 ? Math.min(1024, ctxTrain) : 1024;
            p.ctx = ctx;
            p.need = fileSize + kvPerToken * ctx + OVERHEAD;
            // past the planned budget, but Android might still make room by closing other apps
            p.fit = p.need <= phone.ramTotal * 0.7 - 1.0 * PhoneSpec.GiB ? Fit.TIGHT : Fit.NO;
        } else {
            p.fit = p.need <= budget * 0.75 ? Fit.GOOD : Fit.OK;
        }
        if (p.fit != Fit.NO && p.need > phone.ramFreeNow - phone.reserve() && phone.ramFreeNow > 0) {
            p.note = "Needs more than is free right now, so Android will close some background apps.";
        }
        if (p.fit == Fit.TIGHT) {
            p.note = "Larger than Dofit plans for on this phone. It may load, or Android may close it.";
        }
        // Each new token reads the whole model (but its lookup table) and the conversation memory once.
        double bytesPerToken = Math.max(fileSize / 4, fileSize - Math.max(0, tableBytes))
                + kvPerToken * Math.min(p.ctx, 1024);
        p.measured = measuredBw > 0;
        double bw = p.measured ? measuredBw : phone.guessedBandwidth();
        p.tokS = bw / bytesPerToken;
        p.tokLow = p.tokS * (p.measured ? MEASURED_LOW : GUESS_LOW);
        p.tokHigh = p.tokS * (p.measured ? MEASURED_HIGH : GUESS_HIGH);
        return p;
    }

    /** Memory bandwidth implied by a measured speed (for later estimates). */
    static double bandwidthFrom(double tokS, long fileSize, long kvPerToken, int ctxUsed) {
        return tokS * (fileSize + kvPerToken * Math.max(0, Math.min(ctxUsed, 1024)));
    }

    static String gb(long bytes) {
        return String.format(Locale.US, "%.1f GB", bytes / 1e9);
    }
}
