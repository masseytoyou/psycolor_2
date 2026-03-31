import os
import uuid
import hashlib
from datetime import datetime
from io import BytesIO
from typing import Dict, List, Optional, Tuple

import pandas as pd
import psycopg2
import streamlit as st
from openai import OpenAI
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfgen import canvas

st.set_page_config(page_title="Psycolor 플랫폼", page_icon="🧠", layout="wide")

# ==========================================
# 1. 설정 및 상수
# ==========================================
INDEX_CSV_URL = "https://docs.google.com/spreadsheets/d/1rAgPIi_o0NsBfF89wAbUr3hwg0PX2w115twdyW9p2BQ/export?format=csv&gid=0"
SUBTEST_CSV_URL = "https://docs.google.com/spreadsheets/d/1rAgPIi_o0NsBfF89wAbUr3hwg0PX2w115twdyW9p2BQ/export?format=csv&gid=978787284"
MODEL_NAME = "gpt-4o-mini"

SELECTION = {
    "K-WPPSI-IV_A": {"VCI": ["RV", "PN"], "PSI": ["BD", "OA"], "FSIQ": []},
    "K-WPPSI-IV_B": {"VCI": ["VC", "IN", "SI", "CO", "RV", "PN"], "VSI": ["BD", "OA"], "FRI": ["MR", "PC"], "WMI": ["PM", "ZL"], "PSI": ["BS", "CA", "CAR", "CAS", "AC"], "FSIQ": []},
    "K-WISC-V": {"VCI": ["SI", "VC", "IN", "CO"], "VSI": ["BD", "VP"], "WMI": ["DS", "AR", "LN"], "PSI": ["CD", "SS", "CA"], "FSIQ": []},
    "K-WAIS-IV": {"VCI": ["SI", "VC", "IN", "CO"], "PRI": ["BD", "MR", "VP", "FW", "PCm"], "WMI": ["DS", "AR", "LN"], "PSI": ["CD", "SS", "CA"], "FSIQ": []},
}

ROLES = {
    "general": "일반 이용자",
    "senior": "시니어 이용자",
    "expert": "전문가",
    "admin": "관리자(어드민)"
}

# ==========================================
# 2. 유틸리티 함수 (비밀번호, OpenAI, PDF)
# ==========================================
def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode()).hexdigest()

def get_api_key() -> Optional[str]:
    env_key = os.getenv("OPENAI_API_KEY")
    if env_key: return env_key
    try: return st.secrets["OPENAI_API_KEY"]
    except: return None

@st.cache_data
def load_lookup_tables() -> Tuple[pd.DataFrame, pd.DataFrame]:
    return pd.read_csv(INDEX_CSV_URL), pd.read_csv(SUBTEST_CSV_URL)

@st.cache_data
def get_test_frames(test_type: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df_i, df_s = load_lookup_tables()
    return df_i[df_i["test_type"] == test_type].copy(), df_s[df_s["test_type"] == test_type].copy()

def flatten_subtests(test_type: str) -> List[str]:
    subtests: List[str] = []
    for items in SELECTION[test_type].values(): subtests.extend(items)
    return subtests

def put_index_cla_and_com(test_type: str, index_scores: Dict[str, int]) -> Dict[str, Dict[str, str]]:
    index_df, _ = get_test_frames(test_type)
    result = {}
    for code, score in index_scores.items():
        matched = index_df[index_df["index_code"] == code]
        for _, row in matched.iterrows():
            if row["min_composite_score"] <= score <= row["max_composite_score"]:
                result[code] = {str(row["classification"]): str(row["comment"])}
                break
    return result

def put_subtest_cla_and_com(test_type: str, subtest_scores: Dict[str, int]) -> Dict[str, Dict[str, str]]:
    _, subtest_df = get_test_frames(test_type)
    result = {}
    for code, score in subtest_scores.items():
        matched = subtest_df[subtest_df["subtest_code"] == code]
        for _, row in matched.iterrows():
            if row["min_scaled_score"] <= score <= row["max_scaled_score"]:
                result[code] = {str(row["classification"]): str(row["comment"])}
                break
    return result

def build_prompt(test_type: str, index_cla_com: Dict, subtest_cla_com: Dict, examinee_info: Dict) -> str:
    lines = [
        "너는 심리검사 보고서 문장 정리 도우미다.",
        "반드시 제공된 정보만 사용하라. 없는 사실을 추론하지 마라.",
        "진단명이나 치료 권고를 임의로 추가하지 마라.",
        "공식적이고 자연스러운 한국어 보고서 문체로 작성하라.",
        f"검사 유형은 {test_type}이다.",
        "지표 결과와 소검사 결과는 각각 다른 문단으로 작성하라.\n",
        "[지표 결과]"
    ]
    for key, value in index_cla_com.items():
        cla, com = next(iter(value.items()))
        lines.append(f"- {key}: {cla} / {com}")
    lines.append("\n[소검사 결과]")
    for key, value in subtest_cla_com.items():
        cla, com = next(iter(value.items()))
        lines.append(f"- {key}: {cla} / {com}")
    lines.append("\n위 정보를 바탕으로 전체 결과를 3000자 이내의 자연스러운 한국어 보고서 문단 2개로 작성하라. 첫 번째 문단은 지표(index) 결과 중심, 두 번째 문단은 소검사(subtest) 결과 중심으로 작성하라.")
    lines.append("단, '***'과 같은 기호는 사용하지 말 것.")
    return "\n".join(lines)

def generate_report(prompt: str, model_name: str = MODEL_NAME) -> str:
    api_key = get_api_key()
    if not api_key: raise ValueError("OPENAI_API_KEY가 설정되지 않았습니다.")
    client = OpenAI(api_key=api_key)
    # 최신 OpenAI API 문법 반영
    response = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content

def validate_scores(index_scores: Dict[str, int], subtest_scores: Dict[str, int]) -> List[str]:
    errors = []
    for k, v in index_scores.items():
        if not (40 <= v <= 200): errors.append(f"지표점수 {k}는 40~200 사이여야 합니다.")
    for k, v in subtest_scores.items():
        if not (1 <= v <= 19): errors.append(f"환산점수 {k}는 1~19 사이여야 합니다.")
    return errors

def make_txt_bytes(text: str) -> bytes:
    return text.encode("utf-8")

def make_pdf_bytes(title: str, lines: List[str]) -> bytes:
    buffer = BytesIO()
    c = canvas.Canvas(buffer, pagesize=A4)
    pdfmetrics.registerFont(UnicodeCIDFont("HYSMyeongJo-Medium"))
    width, height = A4
    left_margin, top_margin, bottom_margin = 50, 50, 50
    y = height - top_margin
    line_height = 18
    usable_width = width - (left_margin * 2)

    def wrap_text(text: str, font_name: str, font_size: int, max_width: float) -> List[str]:
        text = str(text)
        if not text: return [""]
        wrapped_lines, current = [], ""
        for ch in text:
            trial = current + ch
            if pdfmetrics.stringWidth(trial, font_name, font_size) <= max_width: current = trial
            else:
                if current: wrapped_lines.append(current)
                current = ch
        if current: wrapped_lines.append(current)
        return wrapped_lines or [""]

    c.setFont("HYSMyeongJo-Medium", 14)
    c.drawString(left_margin, y, title)
    y -= 30

    c.setFont("HYSMyeongJo-Medium", 11)
    for raw_line in lines:
        for split_line in (str(raw_line).splitlines() or [""]):
            for line in wrap_text(split_line, "HYSMyeongJo-Medium", 11, usable_width):
                if y < bottom_margin:
                    c.showPage()
                    c.setFont("HYSMyeongJo-Medium", 11)
                    y = height - top_margin
                c.drawString(left_margin, y, line)
                y -= line_height
    c.save()
    pdf_bytes = buffer.getvalue()
    buffer.close()
    return pdf_bytes

# ==========================================
# 3. 데이터베이스 연동 및 초기화 (PostgreSQL)
# ==========================================
def get_db_url() -> str:
    env_url = os.getenv("DATABASE_URL")
    if env_url: return env_url
    try: return st.secrets["DATABASE_URL"]
    except: raise ValueError("DATABASE_URL이 설정되지 않았습니다.")

def get_connection():
    return psycopg2.connect(get_db_url())

def init_db() -> None:
    conn = get_connection()
    cur = conn.cursor()

    # 1. 기존 보고서 기능 테이블
    cur.execute("""
    CREATE TABLE IF NOT EXISTS test_run (
        test_id TEXT PRIMARY KEY, test_type TEXT NOT NULL, examinee_name TEXT, 
        date_of_birth TEXT, sex TEXT, examiner TEXT, test_date TEXT, created_at TEXT NOT NULL
    )""")
    cur.execute("""
    CREATE TABLE IF NOT EXISTS test_result (
        result_id BIGSERIAL PRIMARY KEY, test_id TEXT NOT NULL REFERENCES test_run(test_id) ON DELETE CASCADE,
        result_type TEXT NOT NULL, result_name TEXT NOT NULL, raw_score INTEGER NOT NULL,
        classification TEXT NOT NULL, comment TEXT NOT NULL
    )""")
    cur.execute("""
    CREATE TABLE IF NOT EXISTS final_report (
        report_id BIGSERIAL PRIMARY KEY, test_id TEXT NOT NULL UNIQUE REFERENCES test_run(test_id) ON DELETE CASCADE,
        prompt TEXT, final_report TEXT NOT NULL, model_name TEXT, created_at TEXT NOT NULL
    )""")

    # 2. 신규 통합 플랫폼용 테이블 (유저, 커뮤니티, 편지함)
    cur.execute("""
    CREATE TABLE IF NOT EXISTS users (
        id SERIAL PRIMARY KEY, username TEXT UNIQUE NOT NULL, password_hash TEXT NOT NULL,
        nickname TEXT UNIQUE, role TEXT NOT NULL, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )""")
    cur.execute("""
    CREATE TABLE IF NOT EXISTS posts (
        id SERIAL PRIMARY KEY, author_id INTEGER REFERENCES users(id), is_anonymous BOOLEAN DEFAULT FALSE,
        title TEXT NOT NULL, content TEXT, image BYTEA, status TEXT DEFAULT 'pending', created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )""")
    cur.execute("""
    CREATE TABLE IF NOT EXISTS comments (
        id SERIAL PRIMARY KEY, post_id INTEGER REFERENCES posts(id) ON DELETE CASCADE,
        author_id INTEGER REFERENCES users(id), content TEXT NOT NULL, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )""")
    cur.execute("""
    CREATE TABLE IF NOT EXISTS likes (
        id SERIAL PRIMARY KEY, post_id INTEGER REFERENCES posts(id) ON DELETE CASCADE,
        user_id INTEGER REFERENCES users(id), UNIQUE(post_id, user_id)
    )""")
    cur.execute("""
    CREATE TABLE IF NOT EXISTS reports_mailbox (
        id SERIAL PRIMARY KEY, sender_id INTEGER REFERENCES users(id), receiver_id INTEGER REFERENCES users(id),
        report_text TEXT NOT NULL, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )""")

    conn.commit()
    cur.close()
    conn.close()

# ==========================================
# 4. DB Data Access 객체 (DAO)
# ==========================================
# --- 보고서 원본 로직 ---
def save_test_run(test_type, examinee_info, index_scores, subtest_scores, index_cla_com, subtest_cla_com, prompt, final_report) -> str:
    test_id = uuid.uuid4().hex
    now = datetime.now().isoformat(timespec="seconds")
    conn = get_connection()
    cur = conn.cursor()
    try:
        cur.execute("""
        INSERT INTO test_run (test_id, test_type, examinee_name, date_of_birth, sex, examiner, test_date, created_at)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)""", 
        (test_id, test_type, examinee_info.get("이름", ""), examinee_info.get("생년월일", ""), examinee_info.get("성별", ""), examinee_info.get("검사자", ""), examinee_info.get("검사일", ""), now))

        for res_name, raw in index_scores.items():
            if res_name in index_cla_com:
                cla, com = next(iter(index_cla_com[res_name].items()))
                cur.execute("INSERT INTO test_result (test_id, result_type, result_name, raw_score, classification, comment) VALUES (%s, %s, %s, %s, %s, %s)", (test_id, "index", res_name, raw, cla, com))

        for res_name, raw in subtest_scores.items():
            if res_name in subtest_cla_com:
                cla, com = next(iter(subtest_cla_com[res_name].items()))
                cur.execute("INSERT INTO test_result (test_id, result_type, result_name, raw_score, classification, comment) VALUES (%s, %s, %s, %s, %s, %s)", (test_id, "subtest", res_name, raw, cla, com))

        cur.execute("INSERT INTO final_report (test_id, prompt, final_report, model_name, created_at) VALUES (%s, %s, %s, %s, %s)", (test_id, prompt, final_report, MODEL_NAME, now))
        conn.commit()
        return test_id
    except:
        conn.rollback()
        raise
    finally:
        cur.close()
        conn.close()

def load_test_runs(limit: int = 50) -> pd.DataFrame:
    conn = get_connection()
    query = """
    SELECT tr.test_id, tr.test_type, tr.examinee_name, tr.date_of_birth, tr.sex, tr.examiner, tr.test_date, fr.model_name, tr.created_at
    FROM test_run tr LEFT JOIN final_report fr ON tr.test_id = fr.test_id ORDER BY tr.created_at DESC LIMIT %s
    """
    df = pd.read_sql_query(query, conn, params=(limit,))
    conn.close()
    return df

# --- 플랫폼 통합 로직 ---
def register_user(username, password, nickname, role) -> bool:
    conn = get_connection()
    cur = conn.cursor()
    try:
        cur.execute("INSERT INTO users (username, password_hash, nickname, role) VALUES (%s, %s, %s, %s)", 
                    (username, hash_password(password), nickname, role))
        conn.commit()
        return True
    except psycopg2.IntegrityError:
        conn.rollback()
        return False
    finally:
        cur.close()
        conn.close()

def authenticate_user(username, password):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT id, username, nickname, role FROM users WHERE username = %s AND password_hash = %s", 
                (username, hash_password(password)))
    user = cur.fetchone()
    cur.close()
    conn.close()
    if user:
        return {"id": user[0], "username": user[1], "nickname": user[2], "role": user[3]}
    return None

def get_all_general_users():
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT id, nickname FROM users WHERE role = 'general'")
    users = cur.fetchall()
    cur.close()
    conn.close()
    return [{"id": u[0], "nickname": u[1]} for u in users]

def create_post(author_id, title, content, image_bytes, is_anonymous):
    status = 'approved' if is_anonymous else 'pending'
    conn = get_connection()
    cur = conn.cursor()
    try:
        cur.execute("INSERT INTO posts (author_id, is_anonymous, title, content, image, status) VALUES (%s, %s, %s, %s, %s, %s)",
                    (author_id, is_anonymous, title, content, psycopg2.Binary(image_bytes) if image_bytes else None, status))
        conn.commit()
    finally:
        cur.close()
        conn.close()

def get_posts(is_anonymous=False, status='approved'):
    conn = get_connection()
    query = """
    SELECT p.id, p.title, p.content, p.image, p.created_at, u.nickname, u.role, p.is_anonymous
    FROM posts p JOIN users u ON p.author_id = u.id
    WHERE p.is_anonymous = %s AND p.status = %s
    ORDER BY p.created_at DESC
    """
    df = pd.read_sql_query(query, conn, params=(is_anonymous, status))
    conn.close()
    return df

def approve_post(post_id):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("UPDATE posts SET status = 'approved' WHERE id = %s", (post_id,))
    conn.commit()
    cur.close()
    conn.close()

def add_comment(post_id, author_id, content):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("INSERT INTO comments (post_id, author_id, content) VALUES (%s, %s, %s)", (post_id, author_id, content))
    conn.commit()
    cur.close()
    conn.close()

def get_comments(post_id):
    conn = get_connection()
    query = """
    SELECT c.content, c.created_at, u.nickname, u.role 
    FROM comments c JOIN users u ON c.author_id = u.id 
    WHERE c.post_id = %s ORDER BY c.created_at ASC
    """
    df = pd.read_sql_query(query, conn, params=(post_id,))
    conn.close()
    return df

def toggle_like(post_id, user_id):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT id FROM likes WHERE post_id = %s AND user_id = %s", (post_id, user_id))
    if cur.fetchone():
        cur.execute("DELETE FROM likes WHERE post_id = %s AND user_id = %s", (post_id, user_id))
    else:
        cur.execute("INSERT INTO likes (post_id, user_id) VALUES (%s, %s)", (post_id, user_id))
    conn.commit()
    cur.close()
    conn.close()

def get_like_count(post_id):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM likes WHERE post_id = %s", (post_id,))
    count = cur.fetchone()[0]
    cur.close()
    conn.close()
    return count

def send_report_to_user(sender_id, receiver_id, report_text):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("INSERT INTO reports_mailbox (sender_id, receiver_id, report_text) VALUES (%s, %s, %s)",
                (sender_id, receiver_id, report_text))
    conn.commit()
    cur.close()
    conn.close()

def get_received_reports(receiver_id):
    conn = get_connection()
    query = """
    SELECT r.id, r.report_text, r.created_at, u.nickname as sender_nickname 
    FROM reports_mailbox r JOIN users u ON r.sender_id = u.id 
    WHERE r.receiver_id = %s ORDER BY r.created_at DESC
    """
    df = pd.read_sql_query(query, conn, params=(receiver_id,))
    conn.close()
    return df

# ==========================================
# 5. UI 컴포넌트 모듈
# ==========================================
def render_auth_page():
    st.title("로그인 및 회원가입")
    tab1, tab2 = st.tabs(["로그인", "회원가입"])

    with tab1:
        with st.form("login_form"):
            l_user = st.text_input("아이디")
            l_pass = st.text_input("비밀번호", type="password")
            if st.form_submit_button("로그인"):
                user = authenticate_user(l_user, l_pass)
                if user:
                    st.session_state['user'] = user
                    st.success(f"{user['nickname']}님 환영합니다!")
                    st.rerun()
                else:
                    st.error("아이디 또는 비밀번호가 틀렸습니다.")

    with tab2:
        with st.form("register_form"):
            r_role = st.selectbox("가입 유형", options=list(ROLES.keys()), format_func=lambda x: ROLES[x])
            r_user = st.text_input("아이디 생성")
            r_pass = st.text_input("비밀번호 생성", type="password")
            
            # 관리자는 닉네임 입력 없이 고정
            if r_role == 'admin':
                r_nick = "관리자"
                st.info("관리자는 별도의 닉네임 설정이 필요하지 않습니다.")
            else:
                r_nick = st.text_input("닉네임 생성 (중복 불가)")
            
            if st.form_submit_button("회원가입"):
                if not r_user or not r_pass or not r_nick:
                    st.error("모든 필드를 입력해주세요.")
                else:
                    success = register_user(r_user, r_pass, r_nick, r_role)
                    if success:
                        st.success("회원가입 완료! 로그인 탭에서 로그인해주세요.")
                    else:
                        st.error("이미 존재하는 아이디거나 닉네임입니다.")

def render_sidebar():
    user = st.session_state['user']
    st.sidebar.title(f"환영합니다, {user['nickname']}님")
    st.sidebar.write(f"권한: {ROLES[user['role']]}")
    if st.sidebar.button("로그아웃"):
        del st.session_state['user']
        st.rerun()

def render_post_item(row, allow_like=True, allow_comment=True, show_expert_mark=False):
    st.markdown(f"### {row['title']}")
    author_display = row['nickname']
    if show_expert_mark and row['role'] == 'expert':
        author_display += " 🩺 (전문가)"
    if row['is_anonymous']:
        author_display = "익명 사용자"
        
    st.caption(f"작성자: {author_display} | 작성일: {row['created_at']}")
    st.write(row['content'])
    if row['image']:
        st.image(row['image'], width=400)
    
    # 좋아요 기능
    if allow_like:
        likes = get_like_count(row['id'])
        if st.button(f"❤️ 좋아요 ({likes})", key=f"like_{row['id']}"):
            toggle_like(row['id'], st.session_state['user']['id'])
            st.rerun()
            
    # 댓글 보기 및 작성
    comments_df = get_comments(row['id'])
    if not comments_df.empty:
        with st.expander(f"댓글 {len(comments_df)}개 보기"):
            for _, crow in comments_df.iterrows():
                c_author = crow['nickname']
                if crow['role'] == 'expert': c_author += " 🩺"
                st.markdown(f"**{c_author}**: {crow['content']}")
                
    if allow_comment:
        with st.form(key=f"comment_form_{row['id']}"):
            comment_text = st.text_input("댓글 달기")
            if st.form_submit_button("등록"):
                if comment_text.strip():
                    add_comment(row['id'], st.session_state['user']['id'], comment_text)
                    st.rerun()
    st.divider()

def render_community(can_post_public=True, can_post_anon=True, can_view_anon=False, can_comment_anon=False, is_admin=False):
    st.header("커뮤니티")
    tab_list = ["공개 커뮤니티", "익명 커뮤니티"]
    if is_admin: tab_list.append("게시글 승인 대기열")
    
    tabs = st.tabs(tab_list)
    
    # 1. 공개 커뮤니티
    with tabs[0]:
        if can_post_public:
            with st.expander("새 공개 게시글 작성"):
                with st.form("public_post_form", clear_on_submit=True):
                    p_title = st.text_input("제목")
                    p_content = st.text_area("내용")
                    p_img = st.file_uploader("이미지 첨부", type=['png', 'jpg', 'jpeg'])
                    if st.form_submit_button("게시글 등록 신청 (관리자 승인 후 등록)"):
                        img_bytes = p_img.read() if p_img else None
                        create_post(st.session_state['user']['id'], p_title, p_content, img_bytes, is_anonymous=False)
                        st.success("등록이 신청되었습니다.")
        
        st.subheader("최신 게시글")
        public_posts = get_posts(is_anonymous=False, status='approved')
        for _, row in public_posts.iterrows():
            render_post_item(row, allow_like=True, allow_comment=True, show_expert_mark=True)

    # 2. 익명 커뮤니티
    with tabs[1]:
        if can_post_anon:
            with st.expander("새 익명 게시글 작성 (전문가만 답변 가능)"):
                with st.form("anon_post_form", clear_on_submit=True):
                    a_title = st.text_input("제목")
                    a_content = st.text_area("내용")
                    a_img = st.file_uploader("이미지 첨부", type=['png', 'jpg', 'jpeg'])
                    if st.form_submit_button("익명 게시글 등록"):
                        img_bytes = a_img.read() if a_img else None
                        create_post(st.session_state['user']['id'], a_title, a_content, img_bytes, is_anonymous=True)
                        st.success("익명 게시물이 등록되었습니다.")
        
        if can_view_anon:
            st.subheader("익명 상담 대기열")
            anon_posts = get_posts(is_anonymous=True, status='approved')
            for _, row in anon_posts.iterrows():
                # 익명 게시판은 좋아요 불가, 전문가는 댓글 가능
                render_post_item(row, allow_like=False, allow_comment=can_comment_anon, show_expert_mark=True)
        else:
            st.info("익명 커뮤니티의 게시글 및 댓글은 전문가만 열람할 수 있습니다. (본인 작성 글 처리 등은 확장 필요)")

    # 3. 관리자 승인 (어드민 전용)
    if is_admin:
        with tabs[2]:
            st.subheader("승인 대기 중인 공개 게시글")
            pending_posts = get_posts(is_anonymous=False, status='pending')
            if pending_posts.empty:
                st.write("승인 대기 중인 게시글이 없습니다.")
            for _, row in pending_posts.iterrows():
                st.markdown(f"**[{row['nickname']}]** {row['title']}")
                st.caption(row['content'])
                if st.button("게시글 승인", key=f"approve_{row['id']}"):
                    approve_post(row['id'])
                    st.success("승인 완료!")
                    st.rerun()
                st.divider()

def render_mailbox(user_id):
    st.header("보고서 수신함")
    reports_df = get_received_reports(user_id)
    if reports_df.empty:
        st.info("수신된 보고서가 없습니다.")
    else:
        for _, row in reports_df.iterrows():
            with st.expander(f"[{row['created_at']}] {row['sender_nickname']} 전문가가 보낸 보고서"):
                st.write(row['report_text'])
                # 다운로드 버튼
                txt_data = make_txt_bytes(row['report_text'])
                st.download_button("TXT 다운로드", data=txt_data, file_name=f"report_{row['id']}.txt", key=f"dl_{row['id']}")

def render_report_generator_ui():
    st.header("보고서 생성기 (전문가용)")
    left, right = st.columns([1, 1])
    with left:
        st.subheader("수검자 정보")
        examinee_info = {
            "이름": st.text_input("이름"),
            "생년월일": st.text_input("생년월일"),
            "성별": st.selectbox("성별", ["", "남", "여", "기타"]),
            "검사자": st.text_input("검사자"),
            "검사일": st.text_input("검사일")
        }

        st.subheader("검사 입력")
        test_type = st.selectbox("검사 유형", list(SELECTION.keys()))
        
        index_scores, subtest_scores = {}, {}
        st.write("지표점수 입력")
        for idx in SELECTION[test_type].keys():
            val = st.number_input(f"{idx} 지표점수", min_value=40, max_value=200, value=None, step=1, key=f"idx_{idx}")
            if val is not None: index_scores[idx] = int(val)
            
        st.write("소검사 환산점수 입력")
        for sub in flatten_subtests(test_type):
            val = st.number_input(f"{sub} 환산점수", min_value=1, max_value=19, value=None, step=1, key=f"sub_{sub}")
            if val is not None: subtest_scores[sub] = int(val)

        if st.button("보고서 생성 및 저장", type="primary", use_container_width=True):
            if not index_scores and not subtest_scores:
                st.error("최소 1개 이상의 점수를 입력해주세요.")
            else:
                errors = validate_scores(index_scores, subtest_scores)
                if errors:
                    for e in errors: st.error(e)
                else:
                    idx_cla = put_index_cla_and_com(test_type, index_scores)
                    sub_cla = put_subtest_cla_and_com(test_type, subtest_scores)
                    prompt = build_prompt(test_type, idx_cla, sub_cla, examinee_info)
                    
                    with st.spinner("AI 보고서 생성 중..."):
                        try:
                            final_report = generate_report(prompt)
                            test_id = save_test_run(test_type, examinee_info, index_scores, subtest_scores, idx_cla, sub_cla, prompt, final_report)
                            st.session_state['latest_report'] = final_report
                            st.success("보고서 생성 및 저장 완료!")
                        except Exception as e:
                            st.error(f"오류 발생: {e}")

    with right:
        if 'latest_report' in st.session_state:
            st.subheader("최종 생성 보고서")
            report_text = st.text_area("결과", st.session_state['latest_report'], height=300)
            
            st.markdown("### 일반 이용자에게 발송")
            gen_users = get_all_general_users()
            if gen_users:
                user_options = {u['nickname']: u['id'] for u in gen_users}
                selected_nick = st.selectbox("수신할 일반 이용자 선택", list(user_options.keys()))
                if st.button("보고서 발송"):
                    send_report_to_user(st.session_state['user']['id'], user_options[selected_nick], report_text)
                    st.success(f"'{selected_nick}' 님에게 발송 완료!")
            else:
                st.info("가입된 일반 이용자가 없습니다.")


# ==========================================
# 6. 역할별 메인 화면 렌더링
# ==========================================
def render_general_user():
    render_sidebar()
    tab1, tab2 = st.tabs(["커뮤니티", "보고서 수신함"])
    with tab1: render_community(can_post_public=True, can_post_anon=True, can_view_anon=False)
    with tab2: render_mailbox(st.session_state['user']['id'])

def render_senior_user():
    render_sidebar()
    st.header("시니어 전용 서비스")
    col1, col2 = st.columns(2)
    with col1:
        st.info("맞춤형 식단을 제안받으세요.")
        if st.button("식단 추천 제공 받기", use_container_width=True):
            st.warning("추후 서비스 오픈 예정")
    with col2:
        st.info("원격으로 건강 상태를 체크하세요.")
        if st.button("비대면 정기 체크", use_container_width=True):
            st.warning("추후 서비스 오픈 예정")

def render_expert():
    render_sidebar()
    tab1, tab2 = st.tabs(["보고서 생성기 & 발송", "커뮤니티 활동"])
    with tab1: render_report_generator_ui()
    with tab2: render_community(can_post_public=True, can_post_anon=False, can_view_anon=True, can_comment_anon=True)

def render_admin():
    render_sidebar()
    tab1, tab2 = st.tabs(["커뮤니티 관리", "보고서 누적 기록 조회"])
    with tab1: 
        render_community(can_post_public=False, can_post_anon=False, can_view_anon=False, is_admin=True)
    with tab2:
        st.header("보고서 생성 누적 기록")
        df = load_test_runs()
        if df.empty: st.info("기록이 없습니다.")
        else: st.dataframe(df, use_container_width=True)

# ==========================================
# 7. 메인 앱 실행 흐름
# ==========================================
def main():
    # 최초 실행시 DB 초기화
    init_db()
    
    # 세션 상태에 유저 정보가 없으면 인증(로그인/회원가입) 페이지 렌더링
    if 'user' not in st.session_state:
        render_auth_page()
    else:
        # 로그인된 역할에 따라 라우팅
        role = st.session_state['user']['role']
        if role == 'general': render_general_user()
        elif role == 'senior': render_senior_user()
        elif role == 'expert': render_expert()
        elif role == 'admin': render_admin()

if __name__ == "__main__":
    main()