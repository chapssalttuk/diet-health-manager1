import json
import urllib.parse
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from google import genai
from google.genai import types

# 1. 페이지 기본 설정
st.set_page_config(page_title="식단 건강 관리 매니저", page_icon="🥗", layout="wide")

# 한글 폰트 깨짐 방지용 Plotly 공통 폰트 설정
KOR_FONT = dict(family="Malgun Gothic, AppleGothic, NanumGothic, sans-serif")

# ==========================================
# 2. CSV 파일 불러오기 (연령별 bmi.csv, 나이별 권장 영양소.csv)
# ==========================================
@st.cache_data
def load_kcal_data():
    candidates = ["나이별 권장 영양소.csv", "전북특별자치도_연령별 권장 열량_20191219 (3).csv"]
    for path in candidates:
        for enc in ["cp949", "utf-8-sig", "euc-kr", "utf-8"]:
            try:
                df = pd.read_csv(path, encoding=enc)
                df["연령"] = pd.to_numeric(df["연령"], errors="coerce")
                df["열량"] = pd.to_numeric(df["열량"], errors="coerce")
                return df
            except Exception:
                continue
    return None

@st.cache_data
def load_bmi_data():
    candidates = ["연령별 bmi.csv", "연령별_체질량_분포_현황_20261126145154.csv"]
    for path in candidates:
        for enc in ["cp949", "utf-8-sig", "euc-kr", "utf-8"]:
            try:
                raw = pd.read_csv(path, encoding=enc)
                df = raw.iloc[1:].copy()
                df.columns = [
                    "연령별", "성별", "계",
                    "저체중(18.5 미만)",
                    "정상체중(18.5~24.9)",
                    "비만1단계(25.0~29.9)",
                    "비만2단계(30.0~39.9)",
                    "비만3단계(40.0 이상)"
                ]
                for c in df.columns[2:]:
                    df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
                return df
            except Exception:
                continue
    return None

# 나이별 한국인 평균 키·몸무게 참고 데이터
AVG_BODY = {
    "19세 이하": {"남성": (170.5, 64.0), "여성": (159.8, 53.0)},
    "20 ~ 24세": {"남성": (174.4, 71.8), "여성": (161.6, 54.8)},
    "25 ~ 29세": {"남성": (174.1, 74.2), "여성": (161.3, 55.8)},
    "30 ~ 34세": {"남성": (174.0, 75.5), "여성": (161.1, 56.8)},
    "35 ~ 39세": {"남성": (173.6, 75.8), "여성": (160.7, 57.5)},
    "40 ~ 44세": {"남성": (172.8, 74.8), "여성": (160.1, 58.0)},
    "45 ~ 49세": {"남성": (171.9, 73.6), "여성": (159.2, 58.2)},
    "50 ~ 54세": {"남성": (170.6, 72.1), "여성": (158.0, 57.9)},
    "55 ~ 59세": {"남성": (169.5, 70.8), "여성": (156.9, 57.2)},
    "60세 이상": {"남성": (167.2, 67.5), "여성": (154.0, 55.8)},
}

def get_bmi_age_group(age):
    if age <= 19: return "19세 이하"
    elif age <= 24: return "20 ~ 24세"
    elif age <= 29: return "25 ~ 29세"
    elif age <= 34: return "30 ~ 34세"
    elif age <= 39: return "35 ~ 39세"
    elif age <= 44: return "40 ~ 44세"
    elif age <= 49: return "45 ~ 49세"
    elif age <= 54: return "50 ~ 54세"
    elif age <= 59: return "55 ~ 59세"
    elif age <= 64: return "60 ~ 64세"
    elif age <= 69: return "65 ~ 69세"
    elif age <= 74: return "70 ~ 74세"
    elif age <= 79: return "75 ~ 79세"
    elif age <= 84: return "80 ~ 84세"
    else: return "85세 이상"

def get_bmi_category(bmi):
    if bmi < 18.5: return "저체중(18.5 미만)"
    elif bmi < 25.0: return "정상체중(18.5~24.9)"
    elif bmi < 30.0: return "비만1단계(25.0~29.9)"
    elif bmi < 40.0: return "비만2단계(30.0~39.9)"
    else: return "비만3단계(40.0 이상)"

def calculate_target_kcal(gender, weight, height, age, activity, goal):
    bmr = (10 * weight + 6.25 * height - 5 * age + 5) if gender == "남성" else (10 * weight + 6.25 * height - 5 * age - 161)
    act_map = {
        "거의 안 함 (좌식)": 1.2,
        "가벼운 운동 (주 1~3회)": 1.375,
        "보통 운동 (주 3~5회)": 1.55,
        "강한 운동 (주 6~7회)": 1.725,
    }
    tdee = bmr * act_map[activity]
    adj = {"다이어트": -400, "유지": 0, "근성장": 250, "체중 증가": 500}
    return round(bmr), round(tdee), max(1200, round(tdee + adj.get(goal, 0)))

kcal_df = load_kcal_data()
bmi_df = load_bmi_data()

# ==========================================
# 3. 사이드바 메뉴 구성
# ==========================================
st.sidebar.title("🧭 식단 건강 관리 매니저")

api_key = st.sidebar.text_input(
    "🔑 Gemini API Key 입력",
    type="password",
    help="Google AI Studio에서 발급받은 무료 API 키를 입력하세요."
)

st.sidebar.divider()

# 목적 선택 (목적을 선택해야 아래 옵션이 나타남)
goal = st.sidebar.selectbox(
    "🎯 나의 목적을 선택하세요",
    ["목적을 선택하세요", "다이어트", "체중 증가", "유지", "근성장"]
)

selected_option = None
if goal != "목적을 선택하세요":
    st.sidebar.success(f"선택된 목적: **{goal}**")
    selected_option = st.sidebar.radio(
        "📌 기능을 선택하세요",
        [
            "옵션 1. 신체 통계·BMI & 탄단지 분석",
            "옵션 2. 보유 음식 맞춤 식단 & 요리법",
            "옵션 3. 주변 음식점 추천 (반경 1km)"
        ]
    )

# ==========================================
# 4. 초기 화면 (목적 미선택 시 프로그램 소개 & 사용법)
# ==========================================
st.title("🥗 식단 건강 관리 매니저")

if goal == "목적을 선택하세요":
    st.info("👋 **식단 건강 관리 매니저**에 오신 것을 환영합니다!")
    st.markdown("""
    ### 📌 이 프로그램은 무엇인가요?
    개인의 신체 정보(나이·키·몸무게), 알레르기 여부, 그리고 건강 목표(**다이어트 · 체중 증가 · 유지 · 근성장**)에 맞춰
    **통계 기반 건강 분석, AI 탄단지 밸런스, 보유 식재료 요리법, 주변 식당 추천**까지 한 번에 제공하는 맞춤형 식습관 관리 앱입니다.

    ### 🚀 사용 방법
    1. 왼쪽 **사이드바** 상단에 **Gemini API Key**를 입력합니다.
    2. 사이드바에서 **나의 목적(다이어트 / 체중 증가 / 유지 / 근성장)**을 선택합니다.
    3. 아래에 나타나는 **옵션 1 ~ 옵션 3** 중 원하는 기능을 선택해 이용하세요.
       - **옵션 1**: 나이·키·몸무게를 입력하면 연령별 권장 칼로리·BMI 그래프와 AI 탄단지 원그래프, 핵심 영양소 가이드를 확인할 수 있습니다.
       - **옵션 2**: 집에 있는 음식과 원하는 스타일을 고르면 아침·점심·저녁 3가지 특화 식단(g·kcal 포함)과 요리법을 추천받습니다.
       - **옵션 3**: 현재 위치를 입력하면 반경 1km 이내 아침·점심·저녁 추천 식당 3곳과 네이버 지도·카카오맵 바로가기 버튼을 제공합니다.
    """)
    with st.expander("🔑 구글 Gemini API Key 무료 발급 방법 보기"):
        st.markdown("""
        1. [Google AI Studio](https://aistudio.google.com/)에 접속해 구글 계정으로 로그인합니다.
        2. 왼쪽 메뉴 또는 상단의 **Get API key** 버튼을 클릭합니다.
        3. **Create API key** 버튼을 눌러 새 키를 생성합니다.
        4. 생성된 키를 복사해 왼쪽 **사이드바의 `Gemini API Key 입력` 칸**에 붙여넣으세요.
        """)

    st.stop()

# ==========================================
# [옵션 1] 나이별 통계 & BMI 분석 + 권장 칼로리·탄단지 원그래프
# ==========================================
if selected_option == "옵션 1. 신체 통계·BMI & 탄단지 분석":
    st.header(f"📊 옵션 1. 신체 통계·BMI & 탄단지 분석 ({goal})")

    if kcal_df is None or bmi_df is None:
        st.error("❌ `연령별 bmi.csv` 또는 `나이별 권장 영양소.csv` 파일을 찾을 수 없습니다. 폴더에 파일을 업로드해 주세요.")
        st.stop()

    # 한 페이지 입력 영역
    # 한 페이지 입력 영역 (알레르기 항목 제거)
    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            gender = st.radio("성별", ["남성", "여성"], horizontal=True)
            age = st.number_input("나이 (세)", min_value=5, max_value=100, value=25)
        with c2:
            height = st.number_input("키 (cm)", min_value=100.0, max_value=230.0, value=170.0, step=0.5)
            weight = st.number_input("몸무게 (kg)", min_value=20.0, max_value=200.0, value=65.0, step=0.5)
        with c3:
            activity = st.selectbox(
                "평소 활동량",
                ["거의 안 함 (좌식)", "가벼운 운동 (주 1~3회)", "보통 운동 (주 3~5회)", "강한 운동 (주 6~7회)"]
            )

        analyze_btn = st.button("📈 통계 분석 & AI 탄단지 추천받기", type="primary", use_container_width=True)

    if analyze_btn:
        # 1) 기본 계산
        bmr, tdee, target_kcal = calculate_target_kcal(gender, weight, height, age, activity, goal)
        user_bmi = round(weight / ((height / 100) ** 2), 1)
        user_bmi_cat = get_bmi_category(user_bmi)
        bmi_age_group = get_bmi_age_group(age)

        # 평균 키/몸무게 참고값
        avg_key = bmi_age_group if bmi_age_group in AVG_BODY else "60세 이상"
        avg_h, avg_w = AVG_BODY[avg_key][gender]

        # 2) CSV: 나이별 권장 열량 추출
        g_code = "M" if gender == "남성" else "F"
        g_kcal_df = kcal_df[kcal_df["분류(X)"].isin([g_code, "C"])].sort_values("연령")
        u_kcal_row = g_kcal_df[g_kcal_df["연령"] == age]
        if u_kcal_row.empty:
            u_kcal_row = g_kcal_df.iloc[(g_kcal_df["연령"] - age).abs().argsort()[:1]]
        csv_rec_kcal = int(u_kcal_row["열량"].values[0])

        # 3) CSV: 동나이대 BMI 분포 추출
        bmi_g_str = "남자" if gender == "남성" else "여자"
        peer_row = bmi_df[(bmi_df["연령별"] == bmi_age_group) & (bmi_df["성별"] == bmi_g_str)].iloc[0]
        categories = [
            "저체중(18.5 미만)", "정상체중(18.5~24.9)",
            "비만1단계(25.0~29.9)", "비만2단계(30.0~39.9)", "비만3단계(40.0 이상)"
        ]
        total_cnt = peer_row["계"]
        ratios = [round((peer_row[cat] / total_cnt) * 100, 1) if total_cnt > 0 else 0 for cat in categories]
        dist_df = pd.DataFrame({
            "BMI 구간": categories,
            "비율(%)": ratios,
            "구분": ["⭐ 나의 구간" if cat == user_bmi_cat else "동나이대 분포" for cat in categories]
        })

        midpoints = [17.5, 21.7, 27.5, 33.0, 42.0]
        est_peer_bmi = round(sum(r * m for r, m in zip(ratios, midpoints)) / 100, 1)
        bmi_diff = round(user_bmi - est_peer_bmi, 1)

        # 상단 지표 출력
        st.subheader(f"👤 {age}세 ({bmi_age_group}) {gender} 신체 및 칼로리 요약")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("동나이대 평균 키 / 몸무게", f"{avg_h}cm / {avg_w}kg", f"나: {height-avg_h:+.1f}cm / {weight-avg_w:+.1f}kg")
        m2.metric("개인 맞춤 목표 칼로리", f"{target_kcal:,} kcal", f"연령 권장: {csv_rec_kcal:,} kcal")
        m3.metric("나의 BMI 지수", f"{user_bmi}", user_bmi_cat.split("(")[0])
        m4.metric("동나이대 추정 평균 BMI", f"{est_peer_bmi}", f"평균 대비 {bmi_diff:+}")

        # 그래프 2개 (연령별 권장 열량 & 동나이대 BMI 구간 분포)
        g1, g2 = st.columns(2)
        with g1:
            fig_kcal = px.line(g_kcal_df, x="연령", y="열량", title=f"나이별 권장 칼로리 통계 ({gender})")
            fig_kcal.add_trace(go.Scatter(
                x=[age], y=[csv_rec_kcal], mode="markers+text",
                marker=dict(size=12, color="#FF4B4B"),
                text=[f"나 ({age}세: {csv_rec_kcal}kcal)"], textposition="top center", name="나의 위치"
            ))
            fig_kcal.update_layout(font=KOR_FONT, yaxis_title="권장 칼로리 (kcal)", xaxis_title="나이 (세)")
            st.plotly_chart(fig_kcal, use_container_width=True)

        with g2:
            fig_bmi = px.bar(
                dist_df, x="BMI 구간", y="비율(%)", color="구분", text_auto=".1f",
                title=f"{bmi_age_group} {gender} BMI 구간별 그래프 (내 BMI: {user_bmi})",
                color_discrete_map={"⭐ 나의 구간": "#FF4B4B", "동나이대 분포": "#4ECDC4"}
            )
            fig_bmi.update_layout(font=KOR_FONT, yaxis_title="동나이대 비율 (%)")
            st.plotly_chart(fig_bmi, use_container_width=True)

        st.info(f"📌 동나이대 추정 평균 BMI({est_peer_bmi})보다 **{abs(bmi_diff)} {'높은' if bmi_diff > 0 else '낮은' if bmi_diff < 0 else '같은'}** 수치입니다.")

        # AI 분석: 목표 추천 + 탄단지 원그래프 + 당류·비타민D·C·철분 가이드
        st.divider()
        st.subheader("🤖 AI 맞춤 목표 추천 & 탄단지 밸런스")
        if not api_key:
            st.warning("⚠️ 사이드바에 Gemini API Key를 입력하시면 AI 추천과 탄단지 원그래프를 볼 수 있습니다.")
        else:
            prompt = f"""
            사용자 정보: {age}세 {gender}, 키 {height}cm, 몸무게 {weight}kg, BMI {user_bmi} ({user_bmi_cat}).
            동나이대 평균 BMI({est_peer_bmi}) 대비 {bmi_diff:+} 차이. 목표: {goal}, 목표 칼로리: {target_kcal}kcal.

            아래 JSON 형식으로만 응답하세요.
            {{
              "recommended_goal": "다이어트, 유지, 체중 증량 중 가장 적합한 1개",
              "goal_reason": "추천 이유 2~3문장",
              "macro_ratio": {{"탄수화물": 50, "단백질": 30, "지방": 20}},
              "macro_reason": "탄단지 비율 추천 이유 1~2문장",
              "nutrients": {{
                "당류": "섭취 가이드",
                "비타민D": "섭취 가이드",
                "비타민C": "섭취 가이드",
                "철분": "섭취 가이드"
              }}
            }}
            """
            with st.spinner("🤖 AI가 신체 데이터와 탄단지 밸런스를 분석 중입니다..."):
                try:
                    client = genai.Client(api_key=api_key)
                    res = client.models.generate_content(
                        model="gemini-3.5-flash",
                        contents=prompt,
                        config=types.GenerateContentConfig(response_mime_type="application/json")
                    )
                    ai_data = json.loads(res.text)

                    st.success(f"🎯 **AI 추천 방향: {ai_data['recommended_goal']}** — {ai_data['goal_reason']}")

                    c_pie, c_nut = st.columns([1, 1])
                    with c_pie:
                        macro = ai_data["macro_ratio"]
                        macro_df = pd.DataFrame({"영양소": list(macro.keys()), "비율(%)": list(macro.values())})
                        fig_pie = px.pie(
                            macro_df, values="비율(%)", names="영양소",
                            title=f"AI 추천 탄단지 밸런스 ({goal})", hole=0.35,
                            color_discrete_sequence=["#FF9F1C", "#2EC4B6", "#E71D36"]
                        )
                        fig_pie.update_traces(textinfo="label+percent")
                        fig_pie.update_layout(font=KOR_FONT)
                        st.plotly_chart(fig_pie, use_container_width=True)
                        st.caption(f"💡 {ai_data.get('macro_reason', '')}")

                    with c_nut:
                        st.markdown("#### 💊 핵심 영양소 관리 가이드 (당류 · 비타민D · 비타민C · 철분)")
                        for k, v in ai_data.get("nutrients", {}).items():
                            st.markdown(f"- **{k}**: {v}")
                except Exception as e:
                    st.error(f"AI 응답 오류: {e}")

        st.caption("*정확하지 않을 수 있습니다.")

# ==========================================
# [옵션 2] 가지고 있는 음식으로 만들 수 있는 식단 & 요리법
# ==========================================
elif selected_option == "옵션 2. 보유 음식 맞춤 식단 & 요리법":
    st.header(f"🍳 옵션 2. 보유 음식 맞춤 식단 & 요리법 ({goal})")

    with st.container(border=True):
        # 1) 개인 맞춤 칼로리 계산을 위한 신체 정보 입력 추가
        b1, b2, b3, b4 = st.columns(4)
        with b1:
            gender_opt2 = st.radio("성별", ["남성", "여성"], horizontal=True, key="opt2_gender")
        with b2:
            age_opt2 = st.number_input("나이 (세)", min_value=5, max_value=100, value=25, key="opt2_age")
        with b3:
            height_opt2 = st.number_input("키 (cm)", min_value=100.0, max_value=230.0, value=170.0, step=0.5, key="opt2_height")
        with b4:
            weight_opt2 = st.number_input("몸무게 (kg)", min_value=20.0, max_value=200.0, value=65.0, step=0.5, key="opt2_weight")

        st.divider()

        # 2) 보유 음식 및 알레르기 입력
        c1, c2 = st.columns([2, 1])
        with c1:
            owned_foods = st.text_input(
                "🧊 현재 가지고 있는 음식을 입력하세요 (쉼표로 구분)",
                placeholder="예: 닭가슴살, 계란, 양배추, 두부, 현미밥, 토마토, 사과"
            )
        with c2:
            allergy_opt2 = st.text_input("🚨 알레르기 제외 식품 (선택)", placeholder="예: 우유, 땅콩")

        meal_style = st.radio(
            "✨ 추가 옵션을 선택하세요",
            [
                "옵션 2-1. 간단한 식사 (빠르고 쉬운 조리)",
                "옵션 2-2. 포만감 중시 (든든하고 배부른 구성)",
                "옵션 2-3. 기타 (완전한 AI 자유 추천)"
            ]
        )

        # 옵션 2-3일 때만 3개, 나머지는 1개 생성
        is_multi = "2-3" in meal_style
        opt_count = 3 if is_multi else 1
        btn_label = "👨‍🍳 아침·점심·저녁 3가지 특화 식단 & 요리법 받기" if is_multi else "👨‍🍳 아침·점심·저녁 맞춤 식단 & 요리법 받기"

        recipe_btn = st.button(btn_label, type="primary", use_container_width=True)

    # 식단 1개를 화면에 그리는 도우미 함수
    def render_meal_option(opt, target_kcal):
        st.success(f"🌟 **특화 포인트:** {opt['specialization']}")
        cols = st.columns(3)
        total_kcal = 0
        for idx, meal_time in enumerate(["아침", "점심", "저녁"]):
            with cols[idx]:
                st.markdown(f"### 🍽️ {meal_time}")
                m_kcal = 0
                for item in opt["meals"].get(meal_time, []):
                    st.write(f"- **{item['food']}**: `{item['grams']}g` (`{item['kcal']} kcal`)")
                    m_kcal += item["kcal"]
                total_kcal += m_kcal
                st.caption(f"소계: **{m_kcal} kcal**")
        st.markdown(f"**📊 하루 총 칼로리: `{total_kcal} kcal`** (내 목표 칼로리: `{target_kcal:,} kcal`)")
        with st.expander("🍳 AI 추천 요리법 보기", expanded=True):
            st.write(opt["recipe"])

    if recipe_btn:
        if not api_key:
            st.warning("⚠️ 사이드바에 Gemini API Key를 먼저 입력해 주세요!")
            st.stop()
        if not owned_foods.strip() and not is_multi:
            st.warning("⚠️ 가지고 있는 음식을 하나 이상 입력해 주세요!")
            st.stop()

        # 입력받은 신체 정보로 개인 목표 칼로리 계산 (기본 활동량: 가벼운 운동 기준)
        _, _, target_kcal_opt2 = calculate_target_kcal(
            gender_opt2, weight_opt2, height_opt2, age_opt2, "가벼운 운동 (주 1~3회)", goal
        )
        st.info(f"🎯 **{gender_opt2}, {age_opt2}세, {height_opt2}cm / {weight_opt2}kg** 기준 **{goal} 목표 칼로리: `{target_kcal_opt2:,} kcal`**에 맞춰 식단을 구성합니다.")

        prompt = f"""
        당신은 전문 영양사이자 요리사입니다.
        - 사용자 신체 정보: {gender_opt2}, {age_opt2}세, 키 {height_opt2}cm, 몸무게 {weight_opt2}kg
        - 일일 목표 칼로리: {target_kcal_opt2} kcal (아침·점심·저녁 합계가 이 목표 칼로리에 최대한 가깝도록 재료의 g 수를 개인화해서 조절하세요)
        - 목적: {goal}
        - 보유한 음식: {owned_foods if owned_foods.strip() else '제한 없음'}
        - 알레르기 제외: {allergy_opt2 if allergy_opt2.strip() else '없음'}
        - 선택한 스타일: {meal_style}

        아침, 점심, 저녁 식단을 총 {opt_count}개의 옵션으로 추천하세요.
        각 옵션이 어떤 점에 특화되어 있는지 설명하고, 모든 재료의 섭취량(g)과 칼로리(kcal), 간단한 요리법을 포함하세요.
        반드시 아래 JSON 형식으로만 응답하세요. (options 배열의 개수는 정확히 {opt_count}개)
        {{
          "options": [
            {{
              "title": "옵션 1: (특화 제목)",
              "specialization": "이 옵션이 어떤 것에 특화되어 있는지 설명",
              "meals": {{
                "아침": [{{"food": "재료명", "grams": 150, "kcal": 200}}],
                "점심": [{{"food": "재료명", "grams": 200, "kcal": 350}}],
                "저녁": [{{"food": "재료명", "grams": 150, "kcal": 250}}]
              }},
              "recipe": "아침/점심/저녁을 맛있게 만드는 간단한 요리법"
            }}
          ]
        }}
        """
        spinner_msg = "🤖 AI가 내 체격에 맞는 3가지 특화 식단을 만들고 있습니다..." if is_multi else "🤖 AI가 내 체격에 맞는 맞춤 식단을 만들고 있습니다..."
        with st.spinner(spinner_msg):
            try:
                client = genai.Client(api_key=api_key)
                res = client.models.generate_content(
                    model="gemini-3.5-flash",
                    contents=prompt,
                    config=types.GenerateContentConfig(response_mime_type="application/json")
                )
                data = json.loads(res.text)
                options = data.get("options", [])

                if options:
                    if is_multi and len(options) > 1:
                        tabs = st.tabs([opt["title"] for opt in options])
                        for tab, opt in zip(tabs, options):
                            with tab:
                                render_meal_option(opt, target_kcal_opt2)
                    else:
                        render_meal_option(options[0], target_kcal_opt2)
            except Exception as e:
                st.error(f"AI 응답 오류: {e}")

        st.caption("*정확하지 않을 수 있습니다.")
# ==========================================
# [옵션 3] 주변 음식점 추천 (반경 1km) - 카카오맵 API 연동
# ==========================================
elif selected_option == "옵션 3. 주변 음식점 추천 (반경 1km)":
    import requests

    st.header(f"📍 옵션 3. 주변 음식점 추천 - 실제 반경 1km ({goal})")

    with st.container(border=True):
        c1, c2 = st.columns([1, 2])
        with c1:
            kakao_api_key = st.text_input(
                "🔑 카카오 REST API Key",
                type="password",
                help="카카오 디벨로퍼스(developers.kakao.com)에서 무료 발급받은 REST API 키를 입력하세요."
            )
        with c2:
            location = st.text_input(
                "🗺️ 옵션 3-1. 현재 내가 있는 곳을 입력하세요",
                placeholder="예: 부산 서면역, 서울 강남역, 홍대입구역"
            )
        place_btn = st.button("🔍 실제 반경 1km 이내 식당 추천받기", type="primary", use_container_width=True)

    with st.expander("🔑 카카오 REST API Key 무료 발급 및 활성화 방법 보기"):
        st.markdown("""
        1. [카카오 디벨로퍼스](https://developers.kakao.com/)에 접속해 카카오 계정으로 로그인합니다.
        2. 상단 **내 애플리케이션** → **애플리케이션 추가하기**를 눌러 새 앱을 만듭니다. (앱 이름·사업자명은 자유롭게 입력)
        3. 생성된 앱을 클릭한 뒤 왼쪽 메뉴 **앱 키**에서 **REST API 키**를 복사합니다.
        4. **[필수 설정]** 왼쪽 메뉴 **제품 설정 → 카카오맵**으로 이동해 **사용 설정을 ON(활성화)**으로 켭니다.
        5. 복사한 **REST API 키**를 위 입력 칸에 붙여넣고 검색 버튼을 누르세요.
        """)

    if place_btn:
        if not api_key:
            st.warning("⚠️ 사이드바에 Gemini API Key를 먼저 입력해 주세요!")
            st.stop()
        if not kakao_api_key.strip():
            st.warning("⚠️ 카카오 REST API Key를 입력해 주세요!")
            st.stop()
        if not location.strip():
            st.warning("⚠️ 현재 위치를 입력해 주세요!")
            st.stop()

        headers = {"Authorization": f"KakaoAK {kakao_api_key.strip()}"}

        with st.spinner(f"🗺️ 카카오맵에서 '{location}' 반경 1km 이내 실제 식당을 검색 중입니다..."):
            try:
                # 1단계: 입력한 위치의 좌표(x, y) 검색
                geo_res = requests.get(
                    "https://dapi.kakao.com/v2/local/search/keyword.json",
                    headers=headers,
                    params={"query": location, "size": 1},
                    timeout=5
                )
                if geo_res.status_code == 401:
                    st.error("❌ 카카오 REST API Key가 올바르지 않습니다. 키를 다시 확인해 주세요.")
                    st.stop()
                geo_docs = geo_res.json().get("documents", [])
                if not geo_docs:
                    st.error(f"❌ '{location}' 위치를 찾을 수 없습니다. 역 이름이나 동 이름으로 다시 입력해 주세요.")
                    st.stop()

                center_x = geo_docs[0]["x"]
                center_y = geo_docs[0]["y"]
                center_name = geo_docs[0]["place_name"]

                # 2단계: 해당 좌표 기준 반경 1km(1000m) 이내 음식점(FD6) 최대 30곳 검색
                real_places = []
                for page in [1, 2]:
                    cat_res = requests.get(
                        "https://dapi.kakao.com/v2/local/search/category.json",
                        headers=headers,
                        params={
                            "category_group_code": "FD6",  # 음식점 카테고리
                            "x": center_x,
                            "y": center_y,
                            "radius": 1000,               # 반경 1km (1000m)
                            "sort": "distance",           # 거리순 정렬
                            "size": 15,
                            "page": page
                        },
                        timeout=5
                    )
                    docs = cat_res.json().get("documents", [])
                    real_places.extend(docs)
                    if cat_res.json().get("meta", {}).get("is_end", True):
                        break

                if not real_places:
                    st.warning(f"⚠️ '{center_name}' 반경 1km 이내에서 검색된 음식점이 없습니다.")
                    st.stop()

                # 식당 정보 매핑용 딕셔너리 & AI 전달용 텍스트 생성
                place_map = {}
                places_text_lines = []
                for p in real_places:
                    name = p["place_name"]
                    category = p.get("category_name", "").split(">")[-1].strip()
                    dist = p.get("distance", "?")
                    place_map[name] = {
                        "distance": dist,
                        "category": category,
                        "address": p.get("road_address_name") or p.get("address_name", ""),
                        "kakao_url": p.get("place_url", "")
                    }
                    places_text_lines.append(f"- {name} (종류: {category}, 거리: {dist}m)")

                places_text = "\n".join(places_text_lines)

                # 3단계: 실제 검색된 식당 목록 중에서만 AI가 목적에 맞게 선별
                prompt = f"""
                당신은 건강 식단 전문가입니다.
                아래는 '{center_name}' 반경 1km 이내에 실제로 존재하는 음식점 목록입니다.
                - 식단 목적: {goal}

                [실제 반경 1km 이내 음식점 목록]
                {places_text}

                반드시 위 목록에 있는 식당 이름만 정확히 그대로 사용하여 '{goal}' 목적에 맞게
                아침, 점심, 저녁에 갈 만한 식당을 각각 3곳씩 골라 추천하세요.
                목록에 없는 식당은 절대 지어내지 마세요.
                반드시 아래 JSON 형식으로만 응답하세요.
                {{
                  "아침": [{{"name": "목록에 있는 정확한 식당명", "menu": "추천 메뉴", "reason": "목적에 맞는 추천 이유"}}],
                  "점심": [{{"name": "목록에 있는 정확한 식당명", "menu": "추천 메뉴", "reason": "목적에 맞는 추천 이유"}}],
                  "저녁": [{{"name": "목록에 있는 정확한 식당명", "menu": "추천 메뉴", "reason": "목적에 맞는 추천 이유"}}]
                }}
                """
                client = genai.Client(api_key=api_key)
                res = client.models.generate_content(
                    model="gemini-3.5-flash",
                    contents=prompt,
                    config=types.GenerateContentConfig(response_mime_type="application/json")
                )
                data = json.loads(res.text)

                st.success(f"✅ **{center_name}** 기준 실제 반경 1km 이내 식당 {len(real_places)}곳 중 목적({goal})에 맞는 곳을 선별했습니다.")

                tabs = st.tabs(["🌅 아침 추천 (3곳)", "☀️ 점심 추천 (3곳)", "🌙 저녁 추천 (3곳)"])
                for tab, meal_time in zip(tabs, ["아침", "점심", "저녁"]):
                    with tab:
                        places = data.get(meal_time, [])
                        for i, p in enumerate(places[:3], 1):
                            p_name = p.get("name", "-")
                            info = place_map.get(p_name, {})
                            dist_txt = f"📏 {info['distance']}m" if info.get("distance") else ""
                            cat_txt = f" | 🏷️ {info['category']}" if info.get("category") else ""
                            addr_txt = info.get("address", "")

                            with st.container(border=True):
                                c_info, c_naver, c_kakao = st.columns([4, 1, 1])
                                with c_info:
                                    st.markdown(f"#### {i}. {p_name}  `{dist_txt}{cat_txt}`")
                                    if addr_txt:
                                        st.caption(f"📍 {addr_txt}")
                                    st.write(f"🥗 **추천 메뉴:** {p.get('menu', '-')}")
                                    st.caption(f"💡 {p.get('reason', '-')}")

                                q = urllib.parse.quote(f"{location} {p_name}")
                                kakao_link = info.get("kakao_url") or f"https://map.kakao.com/link/search/{q}"
                                with c_naver:
                                    st.link_button("네이버 지도 🗺️", f"https://map.naver.com/p/search/{q}", use_container_width=True)
                                with c_kakao:
                                    st.link_button("카카오맵 📍", kakao_link, use_container_width=True)
            except Exception as e:
                st.error(f"검색 또는 AI 응답 중 오류가 발생했습니다: {e}")

        st.caption("*실제 영업시간(아침/저녁 운영 여부)은 카카오맵 또는 네이버 지도 링크에서 확인해 주세요.")
