package app.dofit;

import java.util.ArrayList;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/** The little Markdown that chat models write: ``` code blocks (also one still being written),
 *  `inline code` and **bold**. Plain Java, so the tests run without Android; ChatActivity turns
 *  the parts into styled text. */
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
