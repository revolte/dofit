package app.dofit;

import java.util.ArrayList;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/** The little Markdown that chat models write: ``` code blocks (also one still being written),
 *  `inline code` and **bold**. Plain Java, so the tests run without Android: render() gives the
 *  text a reply shows and the ranges each style covers, Live keeps a growing reply's bubble up to
 *  date by changing only its end, and ChatActivity turns the styles into Android spans. */
final class Markdown {
    static final int TEXT = 0, CODE_BLOCK = 1, CODE = 2, BOLD = 3;

    static final class Part {
        final int kind;
        final String text;
        final String lang;          // for a code block: "python", or "" when not given

        Part(int kind, String text, String lang) {
            this.kind = kind;
            this.text = text;
            this.lang = lang;
        }
    }

    private static final Pattern INLINE = Pattern.compile("`([^`\\n]+)`|\\*\\*([^*\\n]+)\\*\\*");

    private Markdown() {
    }

    static List<Part> parse(String s) {
        List<Part> out = new ArrayList<Part>();
        StringBuilder text = new StringBuilder(), code = null;
        String lang = "";
        String[] lines = s.split("\n", -1);
        for (int i = 0; i < lines.length; i++) {
            String line = lines[i];
            boolean last = i == lines.length - 1;
            String t = line.trim();
            if (t.startsWith("```")) {
                if (code == null) {                     // opening fence
                    inline(text.toString(), out);
                    text.setLength(0);
                    code = new StringBuilder();
                    lang = t.substring(3).trim();
                } else {                                // closing fence
                    out.add(new Part(CODE_BLOCK, trimEnd(code.toString()), lang));
                    code = null;
                }
                continue;
            }
            if (code != null) {
                code.append(line).append(last ? "" : "\n");
            } else {
                text.append(line).append(last ? "" : "\n");
            }
        }
        if (code != null) {                             // still being written
            out.add(new Part(CODE_BLOCK, trimEnd(code.toString()), lang));
        } else {
            inline(text.toString(), out);
        }
        return out;
    }

    /** The code blocks of a reply that have something in them, for the Copy buttons. */
    static List<Part> codeBlocks(String s) {
        List<Part> out = new ArrayList<Part>();
        for (Part p : parse(s)) {
            if (p.kind == CODE_BLOCK && !p.text.trim().isEmpty()) {
                out.add(p);
            }
        }
        return out;
    }

    /** The label of a Copy button: "Copy code", or "Copy python code 2" when there are several. */
    static String copyLabel(Part p, int index, int count) {
        String what = p.lang.isEmpty() ? "code" : p.lang + " code";
        return "Copy " + what + (count > 1 ? " " + (index + 1) : "");
    }

    // ---- showing a reply -------------------------------------------------------------------

    /** Styles of shown text: a code block's language label, a code block's code, `inline code`
     *  and **bold**. ChatActivity turns each into Android spans. */
    static final int S_LANG = 10, S_BLOCK = 11, S_CODE = 12, S_BOLD = 13;

    /** One style over the shown characters [start, end). */
    static final class Span {
        final int style;
        final int start;
        int end;
        Object shown;               // what the bubble made for it (Android spans), for Live

        Span(int style, int start, int end) {
            this.style = style;
            this.start = start;
            this.end = end;
        }
    }

    /** What the reply's bubble shows: the reply with code blocks without their ``` lines (the
     *  language, if given, on a line above the code), `inline code` and **bold** without their
     *  marks, and no newlines at the end. The styled text, appended to b and spans. */
    static void render(String reply, StringBuilder b, List<Span> spans) {
        render(parse(reply), b, spans);
        int n = b.length();
        while (n > 0 && b.charAt(n - 1) == '\n') {
            n--;
        }
        b.setLength(n);
    }

    /** The parts appended to b, without removing newlines at the end. Looks at b's last character,
     *  so the text before a code block can be in b already. */
    private static void render(List<Part> parts, StringBuilder b, List<Span> spans) {
        for (Part p : parts) {
            int start = b.length();
            if (p.kind == CODE_BLOCK) {
                if (start > 0 && b.charAt(start - 1) != '\n') {
                    b.append('\n');
                    start++;
                }
                if (!p.lang.isEmpty()) {
                    b.append(p.lang).append('\n');
                    spans.add(new Span(S_LANG, start, b.length()));
                    start = b.length();
                }
                b.append(p.text.isEmpty() ? " " : p.text);
                spans.add(new Span(S_BLOCK, start, b.length()));
                b.append('\n');
            } else {
                b.append(p.text);
                if (p.kind == CODE) {
                    spans.add(new Span(S_CODE, start, b.length()));
                } else if (p.kind == BOLD) {
                    spans.add(new Span(S_BOLD, start, b.length()));
                }
            }
        }
    }

    /** Where Live shows a reply: the bubble's text and its styles. */
    interface Target {
        /** Replaces the characters [start, end) with text. A style that ends at or after start
         *  may end anywhere afterwards (Live moves it where it belongs); one that begins at or after
         *  start is removed first. */
        void replace(int start, int end, CharSequence text);

        /** Puts a style on [start, end) and returns what it made, for move and remove. */
        Object add(int style, int start, int end);

        void move(Object made, int start, int end);

        void remove(Object made);
    }

    /** Shows a reply that grows token by token, so that each new token costs about as much as
     *  the text that changed, not the whole reply. The reply is parsed again only from the last
     *  line that started outside a code block (what came before can't change), and the bubble
     *  gets only the characters from the first one that differs: its layout is then redone for
     *  the last lines only. The bubble ends up exactly as render() shows the whole reply. */
    static final class Live {
        private final Target target;
        private final StringBuilder shown = new StringBuilder();       // what the target shows
        private final List<Span> shownSpans = new ArrayList<Span>();
        private final StringBuilder out = new StringBuilder();         // the reply up to safe, shown
        private final List<Span> outSpans = new ArrayList<Span>();
        private String last = "";
        private int safe;           // the reply up to here is in out, for good
        private int scanned;        // the reply's complete lines up to here were looked at...
        private boolean inCode;     // ...and this one is inside a code block
        long given;                 // characters given to the target so far

        Live(Target target) {
            this.target = target;
        }

        /** Shows the reply as it is now. Usually the last one with more at its end; anything else
         *  works too, at the cost of a fresh start. */
        void update(String reply) {
            int oldOut = out.length(), oldSpans = outSpans.size();
            if (reply.length() < scanned || !reply.regionMatches(0, last, 0, scanned)) {
                safe = scanned = 0;
                inCode = false;
                out.setLength(0);
                outSpans.clear();
                oldOut = oldSpans = 0;
            }
            int end = reply.lastIndexOf('\n') + 1, newSafe = safe;
            for (int i = scanned; i < end; ) {
                int nl = reply.indexOf('\n', i);
                if (fence(reply, i, nl)) {
                    inCode = !inCode;
                }
                i = nl + 1;
                if (!inCode) {
                    newSafe = i;
                }
            }
            scanned = Math.max(scanned, end);
            if (newSafe > safe) {
                render(parse(reply.substring(safe, newSafe)), out, outSpans);
                safe = newSafe;
            }
            int keep = out.length(), keepSpans = outSpans.size();
            render(parse(reply.substring(safe)), out, outSpans);
            int len = out.length();
            while (len > 0 && out.charAt(len - 1) == '\n') {
                len--;
            }
            show(Math.min(Math.min(oldOut, shown.length()), len), oldSpans, len);
            out.setLength(keep);
            outSpans.subList(keepSpans, outSpans.size()).clear();
            last = reply;
        }

        /** Makes the target show out[0, len) with outSpans. shown and out are the same up to
         *  `same`, and so are their first `sameSpans` styles. */
        private void show(int same, int sameSpans, int len) {
            int d = same, max = Math.min(shown.length(), len);
            while (d < max && shown.charAt(d) == out.charAt(d)) {
                d++;
            }
            // styles that begin before d stay where both have them; the rest are made again
            List<Span> next = new ArrayList<Span>(shownSpans.subList(0, sameSpans));
            List<Span[]> moves = new ArrayList<Span[]>();
            int a = sameSpans, b = sameSpans;
            while (a < shownSpans.size() && shownSpans.get(a).start < d) {
                Span o = shownSpans.get(a);
                Span w = b < outSpans.size() && outSpans.get(b).start < d ? outSpans.get(b) : null;
                if (w != null && w.start == o.start && w.style == o.style) {
                    moves.add(new Span[]{o, w});
                    next.add(o);
                    a++;
                    b++;
                } else if (w != null && w.start < o.start) {
                    moves.add(new Span[]{null, w});
                    next.add(w);
                    b++;
                } else {
                    target.remove(o.shown);
                    a++;
                }
            }
            for (; a < shownSpans.size(); a++) {
                target.remove(shownSpans.get(a).shown);
            }
            if (d < shown.length() || d < len) {
                target.replace(d, shown.length(), out.subSequence(d, len));
                given += len - d;
                shown.setLength(d);
                shown.append(out, d, len);
            }
            for (Span[] m : moves) {
                if (m[0] == null) {
                    m[1].shown = target.add(m[1].style, m[1].start, m[1].end);
                } else if (m[0].end >= d || m[0].end != m[1].end) {    // the replace may have moved it
                    m[0].end = m[1].end;
                    target.move(m[0].shown, m[0].start, m[0].end);
                }
            }
            for (; b < outSpans.size(); b++) {
                Span w = outSpans.get(b);
                w.shown = target.add(w.style, w.start, w.end);
                next.add(w);
            }
            shownSpans.clear();
            shownSpans.addAll(next);
        }

        private static boolean fence(String s, int from, int to) {
            while (from < to && s.charAt(from) <= ' ') {
                from++;
            }
            return s.startsWith("```", from) && from + 3 <= to;
        }
    }

    private static void inline(String s, List<Part> out) {
        if (s.isEmpty()) {
            return;
        }
        Matcher m = INLINE.matcher(s);
        int at = 0;
        while (m.find()) {
            if (m.start() > at) {
                out.add(new Part(TEXT, s.substring(at, m.start()), ""));
            }
            out.add(m.group(1) != null ? new Part(CODE, m.group(1), "") : new Part(BOLD, m.group(2), ""));
            at = m.end();
        }
        if (at < s.length()) {
            out.add(new Part(TEXT, s.substring(at), ""));
        }
    }

    private static String trimEnd(String s) {
        int n = s.length();
        while (n > 0 && (s.charAt(n - 1) == '\n' || s.charAt(n - 1) == ' ')) {
            n--;
        }
        return s.substring(0, n);
    }
}
