package app.dofit;

import android.content.Context;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.View;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.TextView;

/** Colors and small view builders (the screens are built in code, no layout files). */
final class Ui {
    static final int BG = Color.parseColor("#121417");
    static final int CARD = Color.parseColor("#1E2227");
    static final int TEXT = Color.parseColor("#E8EAED");
    static final int DIM = Color.parseColor("#9AA0A6");
    static final int ACCENT = Color.parseColor("#4F8CFF");
    static final int GOOD = Color.parseColor("#34A853");
    static final int OK = Color.parseColor("#7CB342");
    static final int TIGHT = Color.parseColor("#F9AB00");
    static final int NO = Color.parseColor("#EA4335");
    static final int USER_BUBBLE = Color.parseColor("#2B4C7E");
    static final int BOT_BUBBLE = Color.parseColor("#262B31");

    private Ui() {
    }

    static int dp(Context c, float v) {
        return (int) TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v, c.getResources().getDisplayMetrics());
    }

    static GradientDrawable round(Context c, int color, float radiusDp) {
        GradientDrawable g = new GradientDrawable();
        g.setColor(color);
        g.setCornerRadius(dp(c, radiusDp));
        return g;
    }

    static LinearLayout column(Context c) {
        LinearLayout l = new LinearLayout(c);
        l.setOrientation(LinearLayout.VERTICAL);
        return l;
    }

    static LinearLayout row(Context c) {
        LinearLayout l = new LinearLayout(c);
        l.setOrientation(LinearLayout.HORIZONTAL);
        l.setGravity(Gravity.CENTER_VERTICAL);
        return l;
    }

    static LinearLayout card(Context c) {
        LinearLayout l = column(c);
        l.setBackground(round(c, CARD, 14));
        int p = dp(c, 14);
        l.setPadding(p, p, p, p);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        lp.setMargins(0, 0, 0, dp(c, 12));
        l.setLayoutParams(lp);
        return l;
    }

    static TextView text(Context c, String s, float sp, int color, boolean bold) {
        TextView t = new TextView(c);
        t.setText(s);
        t.setTextSize(TypedValue.COMPLEX_UNIT_SP, sp);
        t.setTextColor(color);
        if (bold) {
            t.setTypeface(Typeface.DEFAULT_BOLD);
        }
        t.setLineSpacing(0, 1.15f);
        return t;
    }

    static TextView title(Context c, String s) {
        TextView t = text(c, s, 18, TEXT, true);
        t.setPadding(0, dp(c, 8), 0, dp(c, 8));
        return t;
    }

    static TextView badge(Context c, String s, int color) {
        TextView t = text(c, s, 12, Color.WHITE, true);
        t.setBackground(round(c, color, 10));
        t.setPadding(dp(c, 8), dp(c, 2), dp(c, 8), dp(c, 2));
        return t;
    }

    static Button button(Context c, String s, boolean primary, View.OnClickListener l) {
        Button b = new Button(c);
        b.setText(s);
        b.setAllCaps(false);
        b.setTextColor(primary ? Color.WHITE : TEXT);
        b.setBackground(round(c, primary ? ACCENT : Color.parseColor("#30363D"), 10));
        b.setMinHeight(dp(c, 40));
        b.setMinimumHeight(dp(c, 40));
        b.setPadding(dp(c, 14), 0, dp(c, 14), 0);
        b.setOnClickListener(l);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        // the same margin above and below: rows center their views, and a margin on one side
        // only pushed the button past the row's edge, cutting it off
        lp.setMargins(0, dp(c, 4), dp(c, 8), dp(c, 4));
        b.setLayoutParams(lp);
        return b;
    }

    static int fitColor(Planner.Fit f) {
        switch (f) {
            case GOOD: return GOOD;
            case OK: return OK;
            case TIGHT: return TIGHT;
            default: return NO;
        }
    }
}
