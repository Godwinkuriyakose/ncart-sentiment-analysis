import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
import re, time, json, sqlite3, os
from datetime import datetime

# ─────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="N-Cart | AI Review Intelligence",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ═════════════════════════════════════════════
#  DATABASE — SQLite (ncart.db saved in project folder)
# ═════════════════════════════════════════════
DB_PATH = "ncart.db"

def get_conn():
    return sqlite3.connect(DB_PATH, check_same_thread=False)

def init_db():
    conn = get_conn()
    c = conn.cursor()

    # Users table
    c.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            username  TEXT UNIQUE NOT NULL,
            created   TEXT DEFAULT (datetime('now','localtime'))
        )
    """)

    # Star ratings table (one per user per product)
    c.execute("""
        CREATE TABLE IF NOT EXISTS star_ratings (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            username   TEXT NOT NULL,
            product_id TEXT NOT NULL,
            star       INTEGER NOT NULL,
            updated    TEXT DEFAULT (datetime('now','localtime')),
            UNIQUE(username, product_id)
        )
    """)

    # Reviews table (unlimited per user per product)
    c.execute("""
        CREATE TABLE IF NOT EXISTS reviews (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            username    TEXT NOT NULL,
            product_id  TEXT NOT NULL,
            review_text TEXT NOT NULL,
            label       TEXT NOT NULL,
            confidence  REAL NOT NULL,
            ai_stars    INTEGER NOT NULL,
            user_star   INTEGER DEFAULT 0,
            keywords    TEXT DEFAULT '[]',
            edited      INTEGER DEFAULT 0,
            created     TEXT DEFAULT (datetime('now','localtime')),
            updated     TEXT DEFAULT (datetime('now','localtime'))
        )
    """)

    # Seed default users if empty
    default_users = ["Alice","Bob","Charlie","Diana","Ethan",
                     "Fatima","George","Hannah","Ivan","Julia"]
    for u in default_users:
        c.execute("INSERT OR IGNORE INTO users (username) VALUES (?)", (u,))

    conn.commit()
    conn.close()

# ── DB HELPER FUNCTIONS ───────────────────────

def db_get_all_users():
    conn = get_conn()
    rows = conn.execute("SELECT username FROM users ORDER BY username").fetchall()
    conn.close()
    return [r[0] for r in rows]

def db_add_user(username):
    conn = get_conn()
    try:
        conn.execute("INSERT OR IGNORE INTO users (username) VALUES (?)", (username,))
        conn.commit()
    except: pass
    conn.close()

def db_save_star(username, product_id, star):
    conn = get_conn()
    conn.execute("""
        INSERT INTO star_ratings (username, product_id, star, updated)
        VALUES (?, ?, ?, datetime('now','localtime'))
        ON CONFLICT(username, product_id)
        DO UPDATE SET star=excluded.star, updated=excluded.updated
    """, (username, product_id, star))
    conn.commit()
    conn.close()

def db_delete_star(username, product_id):
    conn = get_conn()
    conn.execute("DELETE FROM star_ratings WHERE username=? AND product_id=?", (username, product_id))
    conn.commit()
    conn.close()

def db_get_star(username, product_id):
    conn = get_conn()
    row = conn.execute(
        "SELECT star FROM star_ratings WHERE username=? AND product_id=?",
        (username, product_id)
    ).fetchone()
    conn.close()
    return row[0] if row else None

def db_get_all_stars(product_id):
    conn = get_conn()
    rows = conn.execute(
        "SELECT username, star FROM star_ratings WHERE product_id=?", (product_id,)
    ).fetchall()
    conn.close()
    return rows  # [(username, star), ...]

def db_add_review(username, product_id, text, label, confidence, ai_stars, user_star, keywords):
    conn = get_conn()
    kw_json = json.dumps(keywords)
    conn.execute("""
        INSERT INTO reviews
        (username, product_id, review_text, label, confidence, ai_stars, user_star, keywords, edited, created, updated)
        VALUES (?,?,?,?,?,?,?,?,0,datetime('now','localtime'),datetime('now','localtime'))
    """, (username, product_id, text, label, confidence, ai_stars, user_star, kw_json))
    conn.commit()
    conn.close()

def db_update_review(review_id, text, label, confidence, ai_stars, user_star, keywords):
    conn = get_conn()
    kw_json = json.dumps(keywords)
    conn.execute("""
        UPDATE reviews SET
            review_text=?, label=?, confidence=?, ai_stars=?,
            user_star=?, keywords=?, edited=1,
            updated=datetime('now','localtime')
        WHERE id=?
    """, (text, label, confidence, ai_stars, user_star, kw_json, review_id))
    conn.commit()
    conn.close()

def db_delete_review(review_id):
    conn = get_conn()
    conn.execute("DELETE FROM reviews WHERE id=?", (review_id,))
    conn.commit()
    conn.close()

def db_get_reviews(product_id):
    conn = get_conn()
    rows = conn.execute("""
        SELECT id, username, review_text, label, confidence, ai_stars,
               user_star, keywords, edited, created, updated
        FROM reviews
        WHERE product_id=?
        ORDER BY created DESC
    """, (product_id,)).fetchall()
    conn.close()
    result = []
    for r in rows:
        result.append({
            'id':         r[0],
            'username':   r[1],
            'text':       r[2],
            'label':      r[3],
            'confidence': r[4],
            'stars':      r[5],
            'user_star':  r[6],
            'keywords':   json.loads(r[7]) if r[7] else [],
            'edited':     bool(r[8]),
            'time':       r[9],
            'updated':    r[10],
        })
    return result

def db_get_user_reviews(username, product_id):
    conn = get_conn()
    rows = conn.execute("""
        SELECT id, review_text, label, confidence, ai_stars,
               user_star, keywords, edited, created
        FROM reviews
        WHERE username=? AND product_id=?
        ORDER BY created DESC
    """, (username, product_id)).fetchall()
    conn.close()
    result = []
    for r in rows:
        result.append({
            'id':         r[0],
            'text':       r[1],
            'label':      r[2],
            'confidence': r[3],
            'stars':      r[4],
            'user_star':  r[5],
            'keywords':   json.loads(r[6]) if r[6] else [],
            'edited':     bool(r[7]),
            'time':       r[8],
        })
    return result

def db_get_user_stats(username):
    """Returns {product_id: {star, review_count}} for sidebar"""
    conn = get_conn()
    stats = {}
    for pid in PRODUCTS:
        star_row = conn.execute(
            "SELECT star FROM star_ratings WHERE username=? AND product_id=?",
            (username, pid)
        ).fetchone()
        count = conn.execute(
            "SELECT COUNT(*) FROM reviews WHERE username=? AND product_id=?",
            (username, pid)
        ).fetchone()[0]
        stats[pid] = {
            'star':  star_row[0] if star_row else None,
            'count': count
        }
    conn.close()
    return stats

def db_all_users_overview():
    """Returns [(username, total_reviews)] for sidebar"""
    conn = get_conn()
    rows = conn.execute("""
        SELECT u.username, COUNT(r.id) as cnt
        FROM users u
        LEFT JOIN reviews r ON u.username = r.username
        GROUP BY u.username
        ORDER BY u.username
    """).fetchall()
    conn.close()
    return rows

# Initialise DB on startup
init_db()


# ─────────────────────────────────────────────
#  CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Noto+Sans:wght@400;600;700;800&display=swap');

html, body, [class*="css"], .stApp, .main,
div[data-testid="stAppViewContainer"], div[data-testid="stHeader"] {
    font-family: 'Noto Sans', Arial, sans-serif !important;
    background-color: #f3f3f3 !important;
    color: #0f1111 !important;
}
section[data-testid="stSidebar"] { background: #131921 !important; }
section[data-testid="stSidebar"] * { color: #fff !important; }
section[data-testid="stSidebar"] .stSelectbox label,
section[data-testid="stSidebar"] .stTextInput label { color: #ff9900 !important; font-weight:700 !important; }
section[data-testid="stSidebar"] input { background:#1e2a3a !important; color:#fff !important; border-color:#444 !important; }
/* Fix sidebar selectbox dropdown */
section[data-testid="stSidebar"] .stSelectbox > div > div {
    background: #1e2a3a !important;
    color: #fff !important;
    border: 1px solid #444 !important;
}
section[data-testid="stSidebar"] .stSelectbox svg { fill: #ff9900 !important; }
/* Fix product card emoji - prevent browser emoji replacement */
.product-card .p-emoji {
    font-size: 3.2rem;
    display: block;
    margin-bottom: 8px;
    font-family: "Segoe UI Emoji", "Apple Color Emoji", "Noto Color Emoji", sans-serif;
    font-style: normal;
    text-rendering: auto;
}
.block-container { padding-top:0 !important; max-width:100% !important; }
footer { visibility:hidden; } #MainMenu { visibility:hidden; }

.top-nav { background:linear-gradient(90deg,#131921,#1e2a3a); padding:14px 32px;
    border-radius:0 0 8px 8px; display:flex; align-items:center; justify-content:space-between; }
.nav-logo { font-size:1.9rem; font-weight:800; color:#fff !important; letter-spacing:-1px; }
.nav-logo span { color:#ff9900 !important; }
.nav-tagline { font-size:.75rem; color:#ccc !important; font-style:italic; }
.nav-badge { background:#ff9900; color:#131921 !important; font-size:.72rem; font-weight:800; padding:4px 14px; border-radius:4px; }
.nav-user  { background:#1e2a3a; color:#ff9900 !important; font-size:.8rem; font-weight:700; padding:6px 14px; border-radius:20px; border:1px solid #ff9900; }
.breadcrumb { background:#fff; padding:7px 20px; font-size:.77rem; color:#007185 !important; border-bottom:1px solid #e3e6ea; }
.section-header { font-size:1.05rem; font-weight:700; color:#0f1111 !important; padding-bottom:8px; border-bottom:2px solid #ff9900; margin-bottom:14px; display:block; }

.product-card { background:#fff !important; border:1.5px solid #ddd; border-radius:8px; padding:18px 14px; text-align:center; transition:all .2s; margin-bottom:6px; min-height:210px; }
.product-card:hover { box-shadow:0 4px 18px rgba(0,0,0,.12); transform:translateY(-2px); border-color:#ff9900; }
.product-card.selected { border:2.5px solid #ff9900; background:#fffbf3 !important; box-shadow:0 0 0 3px rgba(255,153,0,.15); }

.stat-box { background:#fff !important; border:1px solid #ddd; border-radius:6px; padding:16px; text-align:center; }
.stat-num { font-size:2.2rem; font-weight:800; color:#0f1111 !important; line-height:1; }
.stat-label { font-size:.72rem; color:#888 !important; margin-top:4px; text-transform:uppercase; letter-spacing:.5px; }
.stat-box.orange { border-top:3px solid #ff9900; }
.stat-box.green  { border-top:3px solid #067D62; }
.stat-box.red    { border-top:3px solid #CC0C39; }

.result-positive { background:#f0fff4 !important; border:1px solid #9ae6b4; border-left:5px solid #067D62; border-radius:6px; padding:18px 20px; margin:10px 0; }
.result-negative { background:#fff5f5 !important; border:1px solid #feb2b2; border-left:5px solid #CC0C39; border-radius:6px; padding:18px 20px; margin:10px 0; }
.result-title { font-size:1.3rem; font-weight:800; margin-bottom:4px; }
.result-positive .result-title { color:#067D62 !important; }
.result-negative .result-title { color:#CC0C39 !important; }

.rb-row { display:flex; align-items:center; gap:8px; margin-bottom:7px; font-size:.8rem; }
.rb-label { width:44px; color:#007185 !important; font-weight:600; }
.rb-track { flex:1; background:#e8e8e8; border-radius:3px; height:11px; overflow:hidden; }
.rb-fill-pos { height:100%; background:#ff9900; border-radius:3px; }
.rb-fill-neg { height:100%; background:#CC0C39; border-radius:3px; }
.rb-pct { width:32px; text-align:right; color:#888 !important; font-size:.75rem; }

.review-item { background:#fff !important; border:1px solid #e3e6ea; border-radius:6px; padding:14px 16px; margin-bottom:10px; }
.review-item.pos { border-left:4px solid #067D62; }
.review-item.neg { border-left:4px solid #CC0C39; }
.review-top { display:flex; justify-content:space-between; align-items:flex-start; margin-bottom:6px; }
.review-badge-pos { background:#d4edda; color:#067D62 !important; padding:2px 10px; border-radius:20px; font-size:.72rem; font-weight:700; }
.review-badge-neg { background:#f8d7da; color:#CC0C39 !important; padding:2px 10px; border-radius:20px; font-size:.72rem; font-weight:700; }
.review-text { font-size:.87rem; color:#0f1111 !important; line-height:1.55; }
.review-meta { font-size:.72rem; color:#888 !important; margin-top:6px; }
.keyword-chip { display:inline-block; background:#e8f4fd; color:#1a73e8 !important; border:1px solid #bee3f8; border-radius:12px; padding:2px 10px; font-size:.72rem; font-weight:600; margin:2px 2px 0 0; }
.user-badge { display:inline-flex; align-items:center; gap:6px; background:#e8f4fd; border:1px solid #bee3f8; border-radius:20px; padding:3px 12px; font-size:.75rem; font-weight:700; color:#1a73e8 !important; }
.user-badge.you { background:#fff8e1; border-color:#ffe082; color:#f57f17 !important; }
.edit-badge { background:#fff3cd; color:#856404 !important; border:1px solid #ffc107; border-radius:12px; padding:1px 8px; font-size:.68rem; font-weight:700; }
.db-badge { background:#e8f5e9; color:#2e7d32 !important; border:1px solid #a5d6a7; border-radius:12px; padding:2px 10px; font-size:.7rem; font-weight:700; }

.stTextArea > label { color:#0f1111 !important; font-weight:600; }
.stTextArea textarea { border:1.5px solid #a6a6a6 !important; border-radius:4px !important; font-family:'Noto Sans',sans-serif !important; font-size:.9rem !important; background:#fff !important; color:#0f1111 !important; }
.stTextArea textarea:focus { border-color:#ff9900 !important; box-shadow:0 0 0 3px rgba(255,153,0,.12) !important; }
.stSelectbox > div > div { background:#fff !important; color:#0f1111 !important; }
.stButton > button { background:linear-gradient(to bottom,#f7dfa5,#f0c14b) !important; border:1.5px solid #a88734 !important; border-radius:4px !important; color:#111 !important; font-weight:700 !important; font-size:.92rem !important; padding:10px 28px !important; width:100% !important; transition:all .15s !important; }
.stButton > button:hover { background:linear-gradient(to bottom,#f5d78e,#eab82a) !important; box-shadow:0 3px 10px rgba(0,0,0,.15) !important; }
/* Compact edit/delete buttons inside columns */
div[data-testid="column"]:has(button) .stButton > button { padding:5px 12px !important; font-size:.75rem !important; width:auto !important; min-width:0 !important; height:28px !important; line-height:1 !important; }

@keyframes slideIn { from { opacity:0; transform:translateY(14px); } to { opacity:1; transform:translateY(0); } }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  CONSTANTS
# ─────────────────────────────────────────────
PRODUCTS = {
    'headphones': {'emoji':'🎧','name':'SoundPro X200 Headphones','brand':'SoundPro','price':'₹2,499','discount':'38% off','desc':'Wireless Bluetooth · 40hr battery · Active Noise Cancellation'},
    'smartphone': {'emoji':'📱','name':'TechPhone Pro 5G','brand':'TechBrand','price':'₹18,999','discount':'12% off','desc':'108MP Camera · 5000mAh · AMOLED 120Hz Display'},
    'laptop':     {'emoji':'💻','name':'SwiftBook Air 14"','brand':'SwiftBook','price':'₹52,499','discount':'9% off','desc':'Intel i5 12th Gen · 16GB RAM · 512GB SSD · 12hr battery'},
}

KEYWORD_MAP = {
    'battery':('🔋','Battery Life'),'sound':('🔊','Sound Quality'),'audio':('🔊','Audio Quality'),
    'camera':('📷','Camera Quality'),'display':('🖥️','Display Quality'),'screen':('🖥️','Screen Quality'),
    'design':('✨','Design'),'price':('💰','Value for Money'),'value':('💰','Value for Money'),
    'performance':('⚡','Performance'),'speed':('⚡','Speed'),'quality':('🏆','Build Quality'),
    'delivery':('🚚','Delivery'),'heating':('🌡️','Heat Issue'),'lag':('🐢','Lag Issue'),
    'slow':('🐢','Slow Performance'),'charging':('⚡','Charging'),'color':('🎨','Color / Look'),
}

FEAT_ICONS = {'Battery Life':'🔋','Sound Quality':'🔊','Camera Quality':'📷','Display Quality':'🖥️',
              'Performance':'⚡','Build Quality':'🏆','Value for Money':'💰','Design':'✨',
              'Delivery':'🚚','Heat Issue':'🌡️','Lag Issue':'🐢','Charging':'⚡'}

def detect_keywords(text):
    found = {}
    for kw,(icon,label) in KEYWORD_MAP.items():
        if kw in text.lower() and label not in found:
            found[label] = (icon, label)
    return list(found.values())

def render_stars(n, size="1.2rem"):
    html = '<span style="font-size:' + size + ';letter-spacing:1px;">'
    for i in range(1,6):
        html += '<span style="color:' + ('#ff9900' if i<=n else '#ddd') + ';">★</span>'
    return html + '</span>'


# ─────────────────────────────────────────────
#  ML MODEL
# ─────────────────────────────────────────────
def preprocess(text):
    return re.sub(r'\s+',' ', re.sub(r'[^a-z\s]','', text.lower())).strip()

@st.cache_resource(show_spinner=False)
def load_model():
    df = pd.read_csv('reviews.csv')
    df['clean'] = df['review'].apply(preprocess)
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(ngram_range=(1,2), max_features=5000, sublinear_tf=True)),
        ('clf',   MultinomialNB(alpha=0.5))
    ])
    pipeline.fit(df['clean'], df['sentiment'])
    return pipeline

def predict(mdl, text):
    clean   = preprocess(text)
    label   = mdl.predict([clean])[0]
    prob    = mdl.predict_proba([clean])[0]
    classes = mdl.classes_.tolist()
    return label, round(prob[classes.index(label)] * 100, 1)

with st.spinner("🤖 Loading AI model..."):
    try:
        model = load_model(); model_loaded = True
    except Exception as e:
        model_loaded = False
        st.error("❌ Model error: " + str(e))


# ─────────────────────────────────────────────
#  SESSION STATE
# ─────────────────────────────────────────────
for k,v in [('current_user',None),('selected_product','smartphone'),
             ('last_result',None),('editing_review_id',None)]:
    if k not in st.session_state:
        st.session_state[k] = v


# ─────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center;padding:16px 0 10px">
        <div style="font-size:2rem">🛍️</div>
        <div style="color:#ff9900;font-size:1.2rem;font-weight:800;">N-Cart AI</div>
        <div style="color:#888;font-size:.72rem;margin-top:2px">User Management</div>
    </div>
    <hr style="border-color:#333;margin:0 0 12px"/>
    """, unsafe_allow_html=True)

    # DB status badge
    db_size = os.path.getsize(DB_PATH) / 1024 if os.path.exists(DB_PATH) else 0
    st.markdown(
        '<div style="background:#1a3a2a;border:1px solid #2e7d32;border-radius:6px;'
        'padding:8px 12px;margin-bottom:12px;display:flex;align-items:center;gap:8px;">'
        '<span style="font-size:1rem;">🗄️</span>'
        '<div>'
        '<div style="color:#4caf50;font-size:.72rem;font-weight:700;">DATABASE CONNECTED</div>'
        '<div style="color:#888;font-size:.68rem;">ncart.db · ' + f"{db_size:.1f}" + ' KB saved</div>'
        '</div>'
        '</div>',
        unsafe_allow_html=True
    )

    # User login
    st.markdown('<div style="color:#ff9900;font-weight:700;font-size:.85rem;margin-bottom:6px">👤 Login as User</div>', unsafe_allow_html=True)
    all_users = db_get_all_users()
    user_choice = st.selectbox("Select a user to login", ["— Select a user —"] + all_users + ["+ Add new user"])

    if user_choice == "+ Add new user":
        new_name = st.text_input("New username", placeholder="e.g. Rahul, Priya...")
        if st.button("➕ Add & Login", key="add_user"):
            if new_name.strip():
                uname = new_name.strip().title()
                db_add_user(uname)
                st.session_state.current_user = uname
                st.rerun()
    elif user_choice != "— Select a user —":
        # Auto-login when selected
        if st.session_state.current_user != user_choice:
            st.session_state.current_user = user_choice
            st.session_state.last_result  = None
            st.rerun()

    cu = st.session_state.current_user

    if cu:
        # Single clean logged-in box
        st.markdown(
            '<div style="background:#1e2a3a;border:1px solid #ff9900;border-radius:8px;'
            'padding:12px;margin:10px 0;text-align:center;">'
            '<div style="color:#ff9900;font-size:.68rem;font-weight:700;letter-spacing:.5px;margin-bottom:4px">✅ LOGGED IN AS</div>'
            '<div style="color:#fff;font-size:1.05rem;font-weight:800;">👤 ' + cu + '</div>'
            '</div>',
            unsafe_allow_html=True
        )

        # User activity from DB
        st.markdown('<div style="color:#ff9900;font-weight:700;font-size:.82rem;margin-bottom:6px">📊 Your Activity</div>', unsafe_allow_html=True)
        stats = db_get_user_stats(cu)
        for pid, p in PRODUCTS.items():
            s = stats[pid]
            st.markdown(
                '<div style="background:#1e2a3a;border-radius:6px;padding:8px 12px;margin-bottom:5px;">'
                '<div style="font-size:.78rem;color:#ccc;">' + p['emoji'] + ' ' + p['name'].split()[0] + '</div>'
                '<div style="font-size:.72rem;margin-top:3px;">'
                + ('<span style="color:#ff9900;">★ ' + str(s['star']) + '/5</span>' if s['star'] else '<span style="color:#888;">☆ Not rated</span>')
                + ' &nbsp;|&nbsp; <span style="color:#ccc;">💬 ' + str(s['count']) + '</span>'
                + '</div></div>',
                unsafe_allow_html=True
            )

        st.markdown('<hr style="border-color:#333;margin:10px 0"/>', unsafe_allow_html=True)
        if st.button("🚪 Logout", key="logout"):
            st.session_state.current_user = None
            st.rerun()
    else:
        st.markdown(
            '<div style="background:#1e2a3a;border-radius:8px;padding:14px;text-align:center;margin-top:10px;color:#888;font-size:.82rem;">'
            '⚠️ Select a user to submit reviews.</div>',
            unsafe_allow_html=True
        )

    # All users overview from DB
    st.markdown('<hr style="border-color:#333;margin:10px 0"/>', unsafe_allow_html=True)
    st.markdown('<div style="color:#ff9900;font-weight:700;font-size:.82rem;margin-bottom:6px">👥 All Users</div>', unsafe_allow_html=True)
    for uname, cnt in db_all_users_overview():
        is_active = uname == cu
        st.markdown(
            '<div style="display:flex;align-items:center;justify-content:space-between;'
            'background:' + ('#ff9900' if is_active else '#1e2a3a') + ';'
            'border-radius:6px;padding:6px 10px;margin-bottom:4px;">'
            '<span style="font-size:.78rem;color:' + ('#131921' if is_active else '#ccc') + ';font-weight:' + ('700' if is_active else '400') + ';">'
            + ('▶ ' if is_active else '') + uname + '</span>'
            '<span style="font-size:.68rem;color:' + ('#131921' if is_active else '#888') + ';">💬 ' + str(cnt) + '</span>'
            '</div>',
            unsafe_allow_html=True
        )


# ─────────────────────────────────────────────
#  NAV BAR
# ─────────────────────────────────────────────
cu = st.session_state.current_user
user_display = ('👤 ' + cu) if cu else '⚠️ Guest'
st.markdown(
    '<div class="top-nav">'
    '<div><div class="nav-logo">N<span>-Cart</span></div>'
    '<div class="nav-tagline">AI-Powered Product Intelligence · SQLite Powered</div></div>'
    '<div style="display:flex;gap:10px;align-items:center;">'
    '<span class="nav-user">' + user_display + '</span>'
    '<span style="background:#e8f5e9;color:#2e7d32;font-size:.68rem;font-weight:700;'
    'padding:4px 10px;border-radius:4px;border:1px solid #a5d6a7;">🗄️ DB ACTIVE</span>'
    '<div class="nav-badge">IBM AI PROJECT</div>'
    '</div></div>'
    '<div class="breadcrumb">Home &nbsp;›&nbsp; Electronics &nbsp;›&nbsp; '
    '<strong style="color:#0f1111">AI Review Sentiment Analysis</strong></div>',
    unsafe_allow_html=True
)
st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  PRODUCT CARDS
# ─────────────────────────────────────────────
st.markdown('<span class="section-header">🛍️ Select a Product to Analyze Reviews</span>', unsafe_allow_html=True)
col1, col2, col3 = st.columns(3)
for col, (pid_c, p_c) in zip([col1,col2,col3], PRODUCTS.items()):
    all_stars_c = db_get_all_stars(pid_c)
    all_revs_c  = db_get_reviews(pid_c)
    avg_r = round(sum(s for _,s in all_stars_c) / len(all_stars_c), 1) if all_stars_c else 0
    s_html = ('★'*round(avg_r) + '☆'*(5-round(avg_r))) if all_stars_c else '☆☆☆☆☆'
    sel = "selected" if st.session_state.selected_product == pid_c else ""
    with col:
        st.markdown(
            '<div class="product-card ' + sel + '">'
            '<div class="p-emoji">' + p_c['emoji'] + '</div>'
            '<div style="font-weight:700;font-size:.92rem;color:#0f1111">' + p_c['name'] + '</div>'
            '<div style="font-size:.75rem;color:#565959;margin-bottom:6px">' + p_c['brand'] + '</div>'
            '<div style="color:#ff9900;font-size:1rem;margin:4px 0">' + s_html + '</div>'
            '<div style="font-size:.72rem;color:#888;margin-bottom:8px">'
            + str(len(all_revs_c)) + ' reviews · ' + str(len(all_stars_c)) + ' ratings'
            + '</div>'
            '<div style="font-size:1rem;font-weight:700;color:#0f1111">' + p_c['price']
            + ' <span style="font-size:.72rem;color:#cc0c39;font-weight:700">' + p_c['discount'] + '</span></div>'
            '</div>',
            unsafe_allow_html=True
        )
        if st.button(p_c['emoji'] + " Select " + p_c['name'].split()[0], key="sel_"+pid_c):
            st.session_state.selected_product = pid_c
            st.session_state.last_result = None
            st.session_state.editing_review_id = None
            st.rerun()

st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  ACTIVE PRODUCT DATA (fresh from DB)
# ─────────────────────────────────────────────
pid       = st.session_state.selected_product
p         = PRODUCTS[pid]
all_revs  = db_get_reviews(pid)
all_stars = db_get_all_stars(pid)
star_vals = [s for _,s in all_stars]

total_reviews = len(all_revs)
total_ratings = len(star_vals)
avg_stars     = round(sum(star_vals)/total_ratings, 1) if star_vals else 0.0
pos_c         = sum(1 for r in all_revs if r['label']=='positive')
neg_c         = total_reviews - pos_c

cu_star       = db_get_star(cu, pid) if cu else None
has_rated     = cu_star is not None
cu_reviews    = db_get_user_reviews(cu, pid) if cu else []

left, right = st.columns([1, 1.6], gap="medium")


# ══════════════════════════════════════════════
#  LEFT PANEL
# ══════════════════════════════════════════════
with left:

    # Product summary
    filled = '★'*round(avg_stars) + '☆'*(5-round(avg_stars))
    st.markdown(
        '<div style="background:#fff;border:1px solid #ddd;border-radius:8px;padding:18px;margin-bottom:14px">'
        '<div style="font-size:.75rem;font-weight:700;color:#565959;text-transform:uppercase;letter-spacing:.5px;margin-bottom:6px">'
        + p['emoji'] + ' ' + p['name'] + '</div>'
        '<div style="font-size:.78rem;color:#666;margin-bottom:14px">' + p['desc'] + '</div>'
        '<div style="display:flex;align-items:flex-end;gap:14px">'
        '<div style="font-size:3.5rem;font-weight:800;color:#0f1111;line-height:1">' + (str(avg_stars) if total_ratings else '—') + '</div>'
        '<div><div style="color:#ff9900;font-size:1.3rem">' + (filled if total_ratings else '☆☆☆☆☆') + '</div>'
        '<div style="font-size:.9rem;color:#565959">out of 5</div>'
        '<div style="font-size:.72rem;color:#067D62;font-weight:700">✔ ' + str(total_ratings) + ' ratings · ' + str(total_reviews) + ' reviews</div>'
        '</div></div></div>',
        unsafe_allow_html=True
    )

    # Rating breakdown
    if star_vals:
        counts = {5:0,4:0,3:0,2:0,1:0}
        for s in star_vals: counts[s] = counts.get(s,0)+1
        bars = ""
        for sn in [5,4,3,2,1]:
            pct = round((counts[sn]/total_ratings)*100)
            cls = 'pos' if sn>=3 else 'neg'
            bars += ('<div class="rb-row"><span class="rb-label">'+str(sn)+' ⭐</span>'
                     '<div class="rb-track"><div class="rb-fill-'+cls+'" style="width:'+str(pct)+'%"></div></div>'
                     '<span class="rb-pct">'+str(pct)+'%</span></div>')
        st.markdown(
            '<div style="background:#fff;border:1px solid #ddd;border-radius:8px;padding:18px;margin-bottom:14px">'
            '<span class="section-header" style="font-size:.88rem">⭐ Star Rating Breakdown</span>'
            + bars
            + '<div style="font-size:.7rem;color:#888;margin-top:6px">Based on ' + str(total_ratings) + ' star ratings saved in database</div>'
            '</div>', unsafe_allow_html=True
        )
    else:
        st.markdown(
            '<div style="background:#fff;border:1px solid #ddd;border-radius:8px;padding:18px;margin-bottom:14px">'
            '<span class="section-header" style="font-size:.88rem">⭐ Star Rating Breakdown</span>'
            '<div style="color:#aaa;font-size:.82rem;text-align:center;padding:12px 0;font-style:italic">Be the first to rate!</div>'
            '</div>', unsafe_allow_html=True
        )

    # Stats
    c1,c2,c3 = st.columns(3)
    c1.markdown('<div class="stat-box orange"><div class="stat-num">'+str(total_reviews)+'</div><div class="stat-label">Reviews</div></div>', unsafe_allow_html=True)
    c2.markdown('<div class="stat-box green"><div class="stat-num">'+str(pos_c)+'</div><div class="stat-label">Positive 😊</div></div>', unsafe_allow_html=True)
    c3.markdown('<div class="stat-box red"><div class="stat-num">'+str(neg_c)+'</div><div class="stat-label">Negative 😞</div></div>', unsafe_allow_html=True)
    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

    # Overall summary
    if total_reviews > 0 or total_ratings > 0:
        pos_pct = round((pos_c/total_reviews)*100) if total_reviews else 0
        neg_pct = 100 - pos_pct
        score = avg_stars if total_ratings else (pos_pct / 20.0)

        # Use pos_pct as primary signal when no star ratings yet
        if total_ratings > 0:
            if   score >= 4.2: verdict,vc,ve = "Excellent","#067D62","🏆"
            elif score >= 3.5: verdict,vc,ve = "Good",     "#2e7d32","👍"
            elif score >= 2.8: verdict,vc,ve = "Mixed",    "#e47911","⚖️"
            elif score >= 2.0: verdict,vc,ve = "Poor",     "#CC0C39","👎"
            else:              verdict,vc,ve = "Very Poor","#b71c1c","❌"
        else:
            if   pos_pct >= 80: verdict,vc,ve = "Excellent","#067D62","🏆"
            elif pos_pct >= 60: verdict,vc,ve = "Good",     "#2e7d32","👍"
            elif pos_pct >= 40: verdict,vc,ve = "Mixed",    "#e47911","⚖️"
            elif pos_pct >= 20: verdict,vc,ve = "Poor",     "#CC0C39","👎"
            else:               verdict,vc,ve = "Very Poor","#b71c1c","❌"

        stmts = {
            "Excellent": "Customers are extremely satisfied with the " + p['name'].split()[0] + ". " + str(pos_pct) + "% of reviews are positive. Highly recommended by buyers.",
            "Good":      "Most customers are happy with the " + p['name'].split()[0] + ". " + str(pos_pct) + "% positive reviews. Good overall experience reported.",
            "Mixed":     "Mixed opinions about the " + p['name'].split()[0] + ". " + str(pos_pct) + "% positive vs " + str(neg_pct) + "% negative. Some concerns raised.",
            "Poor":      "Most customers are disappointed with the " + p['name'].split()[0] + ". Only " + str(pos_pct) + "% positive reviews. Several issues reported.",
            "Very Poor": "Customers are highly dissatisfied with the " + p['name'].split()[0] + ". Only " + str(pos_pct) + "% positive out of " + str(total_reviews) + " reviews.",
        }

        # Features from all reviews
        all_features = {}
        for r in all_revs:
            for kw in r.get('keywords',[]):
                all_features[kw[1]] = all_features.get(kw[1],0)+1
        top_feats = sorted(all_features.items(), key=lambda x: x[1], reverse=True)[:5]
        feat_chips = ''.join([
            '<span style="display:inline-flex;align-items:center;gap:4px;background:#f3f3f3;border:1px solid #ddd;'
            'border-radius:20px;padding:3px 10px;font-size:.72rem;font-weight:600;color:#333;margin:2px 2px 0 0;">'
            + FEAT_ICONS.get(f,'📌') + ' ' + f
            + '<span style="background:#ff9900;color:#fff;border-radius:10px;padding:0 5px;font-size:.65rem;margin-left:2px;">'
            + str(c) + '</span></span>'
            for f,c in top_feats
        ])

        # Quotes
        rpos = [r for r in all_revs if r['label']=='positive'][:2]
        rneg = [r for r in all_revs if r['label']=='negative'][:1]
        qhtml = ''.join([
            '<div style="background:#f9f9f9;border-left:3px solid '
            + ('#067D62' if q['label']=='positive' else '#CC0C39')
            + ';border-radius:0 6px 6px 0;padding:10px 12px;margin-bottom:8px;">'
            '<div style="display:flex;align-items:center;gap:6px;margin-bottom:4px;">'
            + ('😊' if q['label']=='positive' else '😞')
            + render_stars(q.get('user_star',q['stars']), "0.9rem")
            + '<span style="font-size:.7rem;color:#1a73e8;font-weight:700;margin-left:4px;">👤 '+q['username']+'</span>'
            '</div>'
            '<div style="font-size:.82rem;color:#333;font-style:italic">&ldquo;'
            + q['text'][:90] + ('...' if len(q['text'])>90 else '')
            + '&rdquo;</div></div>'
            for q in (rpos+rneg)
        ])

        st.markdown(
            '<div style="background:#fff;border:1px solid #ddd;border-radius:8px;padding:18px;margin-bottom:14px">'
            '<div style="font-weight:800;font-size:1rem;color:#0f1111;margin-bottom:12px;padding-bottom:8px;border-bottom:2px solid #ff9900">📊 Overall Summary</div>'
            '<div style="display:flex;align-items:center;gap:14px;margin-bottom:14px">'
            '<div style="text-align:center;background:'+vc+';color:#fff;border-radius:8px;padding:12px 18px;min-width:80px">'
            '<div style="font-size:1.6rem">'+ve+'</div>'
            '<div style="font-size:.82rem;font-weight:800;margin-top:4px">'+verdict+'</div></div>'
            '<div style="flex:1;font-size:.88rem;line-height:1.65;color:#333">'+stmts[verdict]+'</div></div>'
            '<div style="margin-bottom:12px">'
            '<div style="display:flex;justify-content:space-between;font-size:.75rem;font-weight:700;margin-bottom:5px">'
            '<span style="color:#067D62">😊 '+str(pos_pct)+'%</span>'
            '<span style="color:#CC0C39">😞 '+str(neg_pct)+'%</span></div>'
            '<div style="background:#f8d7da;border-radius:20px;height:14px;overflow:hidden">'
            '<div style="width:'+str(pos_pct)+'%;height:100%;background:#067D62;border-radius:20px"></div></div>'
            '<div style="display:flex;justify-content:space-between;font-size:.7rem;color:#888;margin-top:3px">'
            '<span>'+str(pos_c)+' positive</span><span>'+str(neg_c)+' negative</span></div></div>'
            + ('<div style="margin-bottom:12px"><div style="font-size:.78rem;font-weight:700;color:#0f1111;margin-bottom:6px">🔍 Most Discussed:</div>'+feat_chips+'</div>' if top_feats else '')
            + ('<div><div style="font-size:.78rem;font-weight:700;color:#0f1111;margin-bottom:8px">💬 Customers Say:</div>'+qhtml+'</div>' if qhtml else '')
            + '<div style="font-size:.7rem;color:#aaa;margin-top:10px;padding-top:8px;border-top:1px solid #f0f0f0">'
            '🗄️ Powered by SQLite · '+str(total_reviews)+' reviews · '+str(total_ratings)+' ratings stored</div>'
            '</div>',
            unsafe_allow_html=True
        )


# ══════════════════════════════════════════════
#  RIGHT PANEL
# ══════════════════════════════════════════════
with right:

    if not cu:
        st.markdown(
            '<div style="background:#fff3cd;border:1px solid #ffc107;border-radius:8px;'
            'padding:16px 20px;margin-bottom:14px;text-align:center">'
            '<div style="font-size:1.4rem;margin-bottom:6px">⚠️</div>'
            '<div style="font-weight:700;color:#856404">Please login to submit reviews</div>'
            '<div style="font-size:.82rem;color:#856404">Use the sidebar to select or create a user.</div>'
            '</div>',
            unsafe_allow_html=True
        )

    # Review form header
    st.markdown(
        '<div style="background:#fff;border:1px solid #ddd;border-radius:8px;padding:16px 20px;margin-bottom:12px">'
        '<span class="section-header" style="font-size:.95rem;margin-bottom:0">'
        '✍️ Review for ' + p['emoji'] + ' ' + p['name'] + '</span></div>',
        unsafe_allow_html=True
    )

    # ── STAR RATING WIDGET ───────────────────
    st.markdown(
        '<div style="background:#fff;border:1px solid #ddd;border-radius:8px;padding:16px 20px;margin-bottom:12px">'
        '<div style="font-weight:700;font-size:.9rem;color:#0f1111;margin-bottom:10px">⭐ Rate this Product'
        + (' <span style="background:#fff3cd;color:#856404;border:1px solid #ffc107;border-radius:10px;padding:1px 8px;font-size:.68rem">✏️ EDIT ANYTIME</span>' if has_rated else
           ' <span style="background:#e8f5e9;color:#2e7d32;border:1px solid #a5d6a7;border-radius:10px;padding:1px 8px;font-size:.68rem">⚡ FIRST TIME</span>')
        + '</div>',
        unsafe_allow_html=True
    )
    if cu:
        if has_rated:
            st.markdown(
                '<div style="background:#fff8e1;border:1px solid #ffe082;border-radius:6px;'
                'padding:8px 12px;margin-bottom:10px;font-size:.82rem;color:#f57f17">'
                '✅ Your rating: ' + render_stars(cu_star,"1rem") + ' <strong>' + str(cu_star) + '/5</strong>'
                + ' — you can update below</div>',
                unsafe_allow_html=True
            )
        star_options = {"⭐ 1 — Very Bad":1,"⭐⭐ 2 — Bad":2,"⭐⭐⭐ 3 — Average":3,"⭐⭐⭐⭐ 4 — Good":4,"⭐⭐⭐⭐⭐ 5 — Excellent":5}
        sel_star = st.selectbox("Your star rating", list(star_options.keys()), index=(cu_star-1) if has_rated else 4, key="star_sel")
        chosen_star = star_options[sel_star]
        sr1, sr2 = st.columns(2)
        if sr1.button("💾 Save Star Rating", key="save_star"):
            db_save_star(cu, pid, chosen_star)
            st.success("✅ Star rating saved to database!")
            st.rerun()
        if has_rated and sr2.button("🗑️ Remove Rating", key="rm_star"):
            db_delete_star(cu, pid)
            st.rerun()
    else:
        st.markdown('<div style="color:#888;font-size:.82rem;font-style:italic">Login to rate.</div>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)
    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)

    # ── WRITE REVIEW ─────────────────────────
    editing_id = st.session_state.editing_review_id
    edit_entry = next((r for r in cu_reviews if r['id']==editing_id), None) if editing_id else None

    st.markdown(
        '<div style="background:#fff;border:1px solid #ddd;border-radius:8px;padding:16px 20px;margin-bottom:12px">'
        '<div style="font-weight:700;font-size:.9rem;color:#0f1111;margin-bottom:10px">💬 Write a Review '
        '<span style="font-size:.72rem;color:#888;font-weight:400">(no limit — multiple reviews allowed)</span></div>',
        unsafe_allow_html=True
    )

    if cu:
        if edit_entry:
            st.markdown(
                '<div style="background:#fff3cd;border:1px solid #ffc107;border-radius:4px;'
                'padding:6px 12px;font-size:.78rem;color:#856404;margin-bottom:8px">'
                '✏️ Editing review — make changes and click Update</div>',
                unsafe_allow_html=True
            )

        review_input = st.text_area(
            "Your review",
            value=edit_entry['text'] if edit_entry else '',
            placeholder="Share your experience — mention battery, camera, sound, performance, design etc.",
            height=120,
            label_visibility="visible",
            key="review_ta"
        )
        char_count = len(review_input.strip())
        st.markdown(
            '<div style="text-align:right;font-size:.72rem;color:'+('#067D62' if char_count>=10 else '#CC0C39')+'">'
            +('✅' if char_count>=10 else '⚠️')+' '+str(char_count)+' characters</div>',
            unsafe_allow_html=True
        )

        btn_label = "✏️ Update Review" if edit_entry else "🤖 Analyze & Submit Review"
        submitted = st.button(btn_label, key="submit_btn")

        if submitted:
            if char_count < 5:
                st.warning("⚠️ Please write at least 5 characters.")
            elif not model_loaded:
                st.error("❌ AI model not loaded. Check reviews.csv.")
            else:
                with st.spinner("🤖 AI is analyzing your review..."):
                    time.sleep(0.5)
                    label, confidence = predict(model, review_input)
                    keywords = detect_keywords(review_input)

                ai_stars  = 5 if label=='positive' else 2
                user_star = cu_star if has_rated else ai_stars

                if edit_entry:
                    db_update_review(editing_id, review_input, label, confidence, ai_stars, user_star, keywords)
                    st.session_state.editing_review_id = None
                    action_txt = "updated"
                else:
                    db_add_review(cu, pid, review_input, label, confidence, ai_stars, user_star, keywords)
                    action_txt = "saved"

                # Store full result in session state so it survives rerender
                st.session_state.last_result = {
                    'label': label, 'confidence': confidence,
                    'stars': ai_stars, 'user_star': user_star,
                    'text': review_input, 'keywords': keywords,
                    'time': datetime.now().strftime("%d %b %Y, %I:%M %p"),
                    'action': action_txt, 'user': cu
                }
                st.rerun()

        # ── Always show last result if it belongs to current product/user ──
        lr = st.session_state.last_result
        if lr and lr.get('user') == cu:
            emoji   = "😊" if lr['label']=='positive' else "😞"
            stars_h = render_stars(lr['user_star'], "1.2rem")
            badge   = ('<span style="background:#d4edda;color:#067D62;padding:4px 14px;border-radius:20px;'
                       'font-size:.78rem;font-weight:700">✅ POSITIVE</span>'
                       if lr['label']=='positive' else
                       '<span style="background:#f8d7da;color:#CC0C39;padding:4px 14px;border-radius:20px;'
                       'font-size:.78rem;font-weight:700">❌ NEGATIVE</span>')
            bc      = '#067D62' if lr['label']=='positive' else '#CC0C39'
            bg      = '#f0fff4' if lr['label']=='positive' else '#fff5f5'
            bdr     = '#9ae6b4' if lr['label']=='positive' else '#feb2b2'
            preview = lr['text'][:160] + ('...' if len(lr['text'])>160 else '')
            kw_html = ''.join(['<span class="keyword-chip">'+k[0]+' '+k[1]+'</span>' for k in lr['keywords']]) if lr['keywords'] else '<span style="color:#aaa;font-size:.78rem">No specific features detected</span>'

            st.markdown(
                '<div style="background:'+bg+';border:1px solid '+bdr+';border-left:5px solid '+bc+';'
                'border-radius:8px;padding:20px;margin:12px 0;animation:slideIn 0.4s ease">'

                # Top row
                '<div style="display:flex;align-items:center;gap:16px;margin-bottom:16px">'
                '<div style="font-size:3rem;line-height:1">'+emoji+'</div>'
                '<div style="flex:1">'
                '<div style="font-size:1.25rem;font-weight:800;color:'+bc+'">'+lr['label'].title()+' Review Detected</div>'
                + stars_h +
                '<div style="font-size:.75rem;color:#666;margin-top:3px">User Star Rating: <strong>'+str(lr['user_star'])+' / 5</strong></div>'
                '</div>'
                + badge +
                '</div>'

                # Confidence bar
                '<div style="margin-bottom:16px">'
                '<div style="display:flex;justify-content:space-between;font-size:.78rem;color:#555;margin-bottom:6px">'
                '<span>🎯 AI Confidence Score</span>'
                '<strong style="color:'+bc+'">'+str(lr['confidence'])+'%</strong>'
                '</div>'
                '<div style="background:#e0e0e0;border-radius:6px;height:14px;overflow:hidden">'
                '<div style="width:'+str(lr['confidence'])+'%;height:100%;background:'+bc+';border-radius:6px"></div>'
                '</div>'
                '</div>'

                # Review text preview
                '<div style="background:rgba(0,0,0,.05);border-radius:6px;padding:12px 16px;'
                'font-size:.88rem;font-style:italic;color:#333;margin-bottom:14px;'
                'border-left:3px solid '+bc+'">'
                '&ldquo;' + preview + '&rdquo;'
                '</div>'

                # Features
                '<div style="margin-bottom:12px">'
                '<div style="font-size:.75rem;font-weight:700;color:#555;margin-bottom:6px">🔍 Detected Product Features:</div>'
                + kw_html +
                '</div>'

                # Footer
                '<div style="display:flex;align-items:center;justify-content:space-between;'
                'margin-top:12px;padding-top:10px;border-top:1px solid rgba(0,0,0,.08);'
                'font-size:.72rem;color:#888">'
                '<span>🕐 ' + lr['time'] + '</span>'
                '<span>👤 ' + lr['user'] + '</span>'
                '<span style="background:#e8f5e9;color:#2e7d32;border:1px solid #a5d6a7;'
                'border-radius:10px;padding:2px 10px;font-weight:700">'
                '🗄️ ' + lr['action'].title() + ' to DB</span>'
                '</div>'
                '</div>',
                unsafe_allow_html=True
            )
    else:
        st.markdown('<div style="color:#888;font-size:.82rem;font-style:italic">Login to write a review.</div>', unsafe_allow_html=True)
        result_spot = st.empty()

    st.markdown('</div>', unsafe_allow_html=True)
    st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)

    # ── REVIEW FEED (from DB) ─────────────────
    fresh_revs = db_get_reviews(pid)
    st.markdown(
        '<span class="section-header">💬 All Reviews — '+p['emoji']+' '+p['name']
        +' <span style="font-size:.75rem;color:#888;font-weight:400">('+str(len(fresh_revs))+' total · from database)</span></span>',
        unsafe_allow_html=True
    )

    if not fresh_revs:
        st.markdown(
            '<div style="text-align:center;padding:40px 20px;color:#888;background:#fff;border:1.5px dashed #ddd;border-radius:8px">'
            '<div style="font-size:2.5rem;margin-bottom:10px">📝</div>'
            '<div style="font-weight:700;font-size:.95rem;color:#555;margin-bottom:4px">No reviews yet</div>'
            '<div style="font-size:.82rem">Login and write the first review!</div></div>',
            unsafe_allow_html=True
        )
    else:
        for r in fresh_revs[:30]:
            cls     = 'pos' if r['label']=='positive' else 'neg'
            is_mine = (r['username'] == cu)
            u_star  = r.get('user_star', r['stars'])
            stars_h = render_stars(u_star, "0.95rem")
            badge   = '<span class="review-badge-pos">✅ Positive</span>' if cls=='pos' else '<span class="review-badge-neg">❌ Negative</span>'
            kw_list = r.get('keywords', [])
            kw_h    = ''.join(['<span class="keyword-chip">'+k[0]+' '+k[1]+'</span>' for k in kw_list])
            kw_sec  = '<div style="margin-top:7px">'+kw_h+'</div>' if kw_h else ''
            ed_tag  = ' <span class="edit-badge">✏️ Edited</span>' if r.get('edited') else ''
            db_tag  = ' <span class="db-badge">🗄️ DB</span>'
            user_tag = ('<span class="user-badge you">👤 '+r['username']+' (You)</span>' if is_mine
                        else '<span class="user-badge">👤 '+r['username']+'</span>')

            st.markdown(
                '<div class="review-item '+cls+'">'
                '<div class="review-top">'
                '<div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">'
                + stars_h + '<span style="font-size:.82rem;font-weight:700;color:#0f1111">'+str(u_star)+'/5</span>'
                + user_tag + ed_tag + db_tag
                + '</div>' + badge + '</div>'
                '<div class="review-text">&ldquo;'+r['text']+'&rdquo;</div>'
                + kw_sec
                + '<div class="review-meta">🕐 '+r.get('time',r.get('created',''))
                + ' &nbsp;|&nbsp; 🎯 AI: '+str(r['confidence'])+'% — '+r['label'].title()+'</div>'
                '</div>',
                unsafe_allow_html=True
            )

            if is_mine:
                ec1, ec2, _ = st.columns([0.6, 0.7, 5])
                if ec1.button("✏️ Edit", key="edit_"+str(r['id']), help="Edit this review"):
                    st.session_state.editing_review_id = r['id']
                    st.rerun()
                if ec2.button("🗑️ Delete", key="del_"+str(r['id']), help="Delete this review"):
                    db_delete_review(r['id'])
                    st.session_state.editing_review_id = None
                    st.session_state.last_result = None
                    st.rerun()


# ─────────────────────────────────────────────
#  FOOTER
# ─────────────────────────────────────────────
st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)
st.markdown(
    '<div style="background:#131921;padding:20px 28px;border-radius:8px;text-align:center">'
    '<div style="color:#ff9900;font-size:1.15rem;font-weight:800;margin-bottom:5px">N-Cart AI</div>'
    '<div style="color:#ccc;font-size:.78rem">Product Review Sentiment Analysis · IBM Final Year AI Project</div>'
    '<div style="color:#555;font-size:.7rem;margin-top:4px">Python · Streamlit · Scikit-learn · TF-IDF · Naive Bayes · SQLite</div>'
    '</div>',
    unsafe_allow_html=True
)