import os
import random
import nltk
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# 1. पेज सेटिंग्स
st.set_page_config(
    page_title="Bablu Yadav | Data Analyst & AI Portfolio",
    page_icon="📊",
    layout="wide",
)

# कस्टम डार्क थीम और प्रोफेशनल कार्ड स्टाइलिंग (CSS)
st.markdown(
    """
    <style>
    .stApp {
        background-color: #0E1117;
        color: #FAFAFA;
    }
    div[data-testid="stMetric"] {
        background-color: #1A1F2C;
        border: 1px solid #2E364F;
        padding: 15px;
        border-radius: 10px;
    }
    .stButton>button {
        border-radius: 8px;
        border: 1px solid #00D4FF;
        background-color: #1A1F2C;
        color: #FFFFFF;
    }
    .stButton>button:hover {
        background-color: #00D4FF;
        color: #000000;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

# 2. आपके रिज्यूमे का Intents डेटा
intents = [
    {
        "tag": "greeting",
        "patterns": [
            "Hi",
            "Hello",
            "Hey",
            "Good morning",
            "Good evening",
            "How are you",
        ],
        "responses": [
            (
                "Hello! I am Bablu Yadav's AI Portfolio Assistant. Ask me"
                " anything about his skills, projects, internship, or"
                " education!"
            ),
            "Hi there! Welcome to Bablu's portfolio. How can I assist you?",
        ],
    },
    {
        "tag": "about",
        "patterns": [
            "Who are you",
            "Tell me about Bablu",
            "Who is Bablu Yadav",
            "Introduce yourself",
            "Summary",
            "About Bablu",
        ],
        "responses": [
            (
                "Bablu Yadav is an analytical aspiring Data Analyst pursuing"
                " BCA from Kanpur, UP. He has hands-on internship experience"
                " in SQL, Python, Excel, and Power BI, and holds Google"
                " certifications in Data Analytics and AI Essentials."
            )
        ],
    },
    {
        "tag": "creator",
        "patterns": [
            "Who created you",
            "Who made you",
            "Who built this",
            "Developer",
        ],
        "responses": [
            (
                "I was built by Bablu Yadav using Python, NLP (TF-IDF &"
                " Logistic Regression), and Streamlit!"
            )
        ],
    },
    {
        "tag": "skills",
        "patterns": [
            "What are his skills",
            "Technical skills",
            "Tools",
            "Python SQL",
            "Expertise",
            "Skills",
        ],
        "responses": [
            (
                "Bablu's technical stack includes SQL (MySQL), Python (NumPy,"
                " Pandas, Matplotlib, Seaborn), Advanced Excel, and Power BI,"
                " along with EDA, Data Cleaning, Statistical Analysis, and"
                " Prompt Engineering."
            )
        ],
    },
    {
        "tag": "experience",
        "patterns": [
            "Work experience",
            "Internship",
            "Where has he worked",
            "Codec Technologies",
            "Experience",
        ],
        "responses": [
            (
                "Bablu completed a Data Analytics Internship at Codec"
                " Technologies (Jul–Aug 2026), performing end-to-end data"
                " cleaning, EDA in Python/SQL/Excel, and building automated"
                " Power BI dashboards."
            )
        ],
    },
    {
        "tag": "projects",
        "patterns": [
            "Projects",
            "What projects has he done",
            "Employee Attrition Analysis",
            "Portfolio projects",
        ],
        "responses": [
            (
                "His flagship project is 'Employee Attrition Analysis' on 1,470"
                " IBM HR records using Python & Power BI, uncovering a 16.12%"
                " attrition rate driven by low salary and early-career Sales/Lab"
                " roles. He also built this AI Portfolio Assistant!"
            )
        ],
    },
    {
        "tag": "education",
        "patterns": [
            "Education",
            "Qualification",
            "College",
            "Degree",
            "BCA",
            "School",
        ],
        "responses": [
            (
                "Bablu is pursuing a BCA from Allenhouse Business School,"
                " Kanpur (2024–2027) and completed Class XII from Sachidanand"
                " Inter College, Kushinagar (2024)."
            )
        ],
    },
    {
        "tag": "certifications",
        "patterns": [
            "Certifications",
            "Certificates",
            "Courses",
            "Google certification",
        ],
        "responses": [
            (
                "He holds two Google certifications via Coursera: Google Data"
                " Analytics Professional Certificate & Google AI Essentials."
            )
        ],
    },
    {
        "tag": "contact",
        "patterns": [
            "Contact details",
            "Phone",
            "Email",
            "LinkedIn",
            "GitHub",
            "Location",
        ],
        "responses": [
            (
                "Email: babluyadav566323@gmail.com | Phone: +91-6386703069 |"
                " LinkedIn: https://linkedin.com | GitHub:"
                " https://github.com"
            )
        ],
    },
    {
        "tag": "hire",
        "patterns": ["Why hire him", "Why should we hire Bablu", "Strengths"],
        "responses": [
            (
                "Bablu combines strong SQL, Python, and Power BI skills with"
                " real internship experience and Google certifications to turn"
                " raw data into actionable business insights."
            )
        ],
    },
    {
        "tag": "thanks",
        "patterns": ["Thank you", "Thanks", "Great"],
        "responses": [
            "You're welcome! Feel free to ask more about Bablu's work."
        ],
    },

   # --- 1. EXCEL (BASIC TO ADVANCED) ---
    {
        "tag": "excel_skills",
        "patterns": [
            "What do you know in Excel",
            "Basic to advanced Excel",
            "Excel skills",
            "Do you know VLOOKUP or XLOOKUP",
            "Pivot tables and macros",
        ],
        "responses": [
            (
                "In Excel, Bablu covers everything from Basic (Data formatting,"
                " Conditional Formatting, Data Validation, IF/SUMIFS/COUNTIFS)"
                " to Advanced (VLOOKUP, XLOOKUP, INDEX-MATCH, Dynamic Pivot"
                " Tables, Power Query for ETL, and interactive Excel"
                " Dashboards)."
            )
        ],
    },
    # --- 2. SQL (BASIC TO ADVANCED) ---
    {
        "tag": "sql_skills",
        "patterns": [
            "What do you know in SQL",
            "Basic to advanced SQL",
            "SQL skills",
            "Do you know Joins and Window functions",
            "CTE and Subqueries",
            "MySQL knowledge",
        ],
        "responses": [
            (
                "In SQL (MySQL), Bablu is skilled from Basic (SELECT, WHERE,"
                " GROUP BY, HAVING, Aggregations) to Advanced (INNER/LEFT/SELF"
                " Joins, Subqueries, CTEs, Window Functions like RANK,"
                " DENSE_RANK, ROW_NUMBER, LEAD/LAG, and Query Optimization)."
            )
        ],
    },
    # --- 3. POWER BI (BASIC TO ADVANCED) ---
    {
        "tag": "powerbi_skills",
        "patterns": [
            "What do you know in Power BI",
            "Basic to advanced Power BI",
            "Power BI skills",
            "Do you know DAX and Power Query",
            "Data modeling in Power BI",
        ],
        "responses": [
            (
                "In Power BI, Bablu handles end-to-end BI workflows: Power"
                " Query (Data Cleaning & Transformation), Star Schema Data"
                " Modeling, custom DAX measures (CALCULATE, SUMX, Time"
                " Intelligence), KPI cards, Bookmarks, Drill-throughs, and"
                " interactive executive dashboards."
            )
        ],
    },
    # --- 4. PYTHON LIBRARIES (PANDAS, MATPLOTLIB, SEABORN) ---
    {
        "tag": "python_libraries",
        "patterns": [
            "Python libraries",
            "What do you know in Pandas",
            "Matplotlib and Seaborn",
            "How do you use Python for data analysis",
            "Data cleaning in Python",
        ],
        "responses": [
            (
                "Bablu uses NumPy for numerical arrays, Pandas for data"
                " manipulation (handling missing values, merging, groupby,"
                " filtering), Matplotlib for custom plots, and Seaborn for"
                " statistical visualizations like heatmaps, boxplots, and"
                " distribution plots during EDA."
            )
        ],
    },
    # --- 5. PERSONALITY & STRENGTHS ---
    {
        "tag": "personality",
        "patterns": [
            "Describe your personality",
            "What kind of person is Bablu",
            "Tell me about your personality",
            "Core personality traits",
        ],
        "responses": [
            (
                "Bablu has an analytical, curious, and solution-oriented"
                " personality. He stays calm under pressure, pays strong"
                " attention to detail when validating data, and loves"
                " translating complex numbers into simple stories."
            )
        ],
    },
    # --- 6. LEADERSHIP & OWNERSHIP ---
    {
        "tag": "leadership",
        "patterns": [
            "Leadership skills",
            "Have you shown leadership",
            "Can you lead a project",
            "Leadership qualities",
        ],
        "responses": [
            (
                "Bablu demonstrates leadership by taking end-to-end ownership"
                " of his projects—from defining the problem statement to"
                " delivering actionable insights—and proactively helping peers"
                " debug SQL/Python queries and structure dashboards."
            )
        ],
    },
    # --- 7. TEAMWORK & COLLABORATION ---
    {
        "tag": "teamwork",
        "patterns": [
            "Teamwork",
            "Can you work in a team",
            "Team collaboration",
            "How do you handle team conflicts",
        ],
        "responses": [
            (
                "Bablu thrives in collaborative environments. During his remote"
                " internship at Codec Technologies, he communicated clearly"
                " with mentors and teammates, welcomed constructive feedback,"
                " and aligned his analysis with business goals."
            )
        ],
    },
    # --- 8. WORKING ENVIRONMENT ---
    {
        "tag": "work_environment",
        "patterns": [
            "Preferred working environment",
            "Remote or office",
            "Can you work under pressure",
            "Work culture preference",
            "Hybrid work",
        ],
        "responses": [
            (
                "Bablu is adaptable to any professional environment—whether"
                " Remote, Hybrid, or On-site. Having completed a remote"
                " internship, he is self-disciplined and comfortable in"
                " fast-paced, data-driven teams."
            )
        ],
    },
    # --- 9. SHIFT TIMINGS & FLEXIBILITY ---
    {
        "tag": "shift_timings",
        "patterns": [
            "Are you comfortable with night shifts",
            "Shift timings",
            "Flexible with shifts",
            "Rotational shifts",
            "Working hours",
        ],
        "responses": [
            (
                "Yes, Bablu is completely flexible with shift timings—including"
                " day, rotational, or global client shifts—and is committed to"
                " meeting project deadlines reliably."
            )
        ],
    },
    
]

# 3. मॉडल ट्रेनिंग
vectorizer = TfidfVectorizer()
clf = LogisticRegression(random_state=0, max_iter=10000)

tags, patterns = [], []
for intent in intents:
  for pattern in intent["patterns"]:
    tags.append(intent["tag"])
    patterns.append(pattern)

clf.fit(vectorizer.fit_transform(patterns), tags)


def chatbot_response(input_text):
  tag = clf.predict(vectorizer.transform([input_text]))[0]
  for intent in intents:
    if intent["tag"] == tag:
      return random.choice(intent["responses"])


# 4. अपग्रेडेड साइडबार (Profile + Tech Badges + Resume Download)
with st.sidebar:
  st.markdown("## 👨‍💻 Bablu Yadav")
  st.markdown("**Data Analyst | BCA Student**")
  st.caption("📍 Kanpur, Uttar Pradesh, India")

  st.markdown("---")
  st.markdown("### 🛠️ Core Stack")
  st.markdown("`SQL (MySQL)` `Python` `Power BI` `Excel` `EDA` `Pandas` `Matplotlib` `Seaborn`")

  st.markdown("---")
  st.markdown("### 🔗 Profiles")
  st.markdown("🌐 [GitHub Portfolio](https://github.com)")
  st.markdown("💼 [LinkedIn Profile](https://linkedin.com)")
  st.markdown("📧 `babluyadav566323@gmail.com`")

  st.markdown("---")
  # Resume Download बटन (यदि PDF उसी फोल्डर में है)
  if os.path.exists("Bablu_Yadav_Resume.pdf"):
    with open("Bablu_Yadav_Resume.pdf", "rb") as pdf_file:
      st.download_button(
          label="📄 Download Resume (PDF)",
          data=pdf_file,
          file_name="Bablu_Yadav_Resume.pdf",
          mime="application/pdf",
          use_container_width=True,
      )

  if st.button("🗑️ Clear Chat", use_container_width=True):
    st.session_state.messages = []
    st.rerun()

# 5. मुख्य हेडिंग और KPI मेट्रिक्स कार्ड्स
st.title("📊 Bablu Yadav — AI Data Portfolio")
st.caption(
    "Interactive AI Assistant & Analytics Showcase | Powered by Python, NLP &"
    " Streamlit"
)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Core Tools", "4+", "SQL, Python, BI, Excel, Pandas, Matplotlib, Seaborn")
m2.metric("HR Data Analyzed", "1,470", "16.12% Attrition Found")
m3.metric("Certifications", "2 Google", "Data Analytics & Google AI")
m4.metric("Internship", "Codec Tech", "Data Analytics Intern")

st.markdown("---")

# 6. दो टैब्स: AI चैटबॉट और प्रोजेक्ट डैशबोर्ड प्रिव्यू
tab1, tab2 = st.tabs(
    ["💬 Ask AI Assistant", "📈 Project Highlights (Attrition Analysis)"]
)

with tab1:
  st.markdown("**💡 Quick Questions:**")
  c1, c2, c3, c4 = st.columns(4)
  quick_prompt = None
  if c1.button("🛠️ Technical Skills", use_container_width=True):
    quick_prompt = "What are his skills?"
  if c2.button("📊 Key Projects", use_container_width=True):
    quick_prompt = "Tell me about his project"
  if c3.button("💼 Internship", use_container_width=True):
    quick_prompt = "Work experience"
  if c4.button("📞 Contact Info", use_container_width=True):
    quick_prompt = "Contact details"

  if "messages" not in st.session_state or len(st.session_state.messages) == 0:
    st.session_state.messages = [{
        "role": "assistant",
        "content": (
            "Hi! 👋 I am **Bablu Yadav's AI Assistant**. Click any button"
            " above or type your question below!"
        ),
    }]

  for message in st.session_state.messages:
    with st.chat_message(message["role"]):
      st.markdown(message["content"])

  with st.form(key="chat_form", clear_on_submit=True):
    col_in, col_btn = st.columns([5, 1])
    user_input = col_in.text_input(
        "Question",
        placeholder="Ask about Bablu's SQL, Python, Power BI, or projects...",
        label_visibility="collapsed",
    )
    submit_btn = col_btn.form_submit_button("Send ➤", use_container_width=True)

  final_query = (
      quick_prompt if quick_prompt else (user_input if submit_btn else None)
  )
  if final_query:
        st.session_state.messages.append({"role": "user", "content": final_query})
        response = chatbot_response(final_query)
        st.session_state.messages.append({"role": "assistant", "content": response})
        st.rerun()

with tab2:
  st.subheader("📊 IBM HR Employee Attrition Analysis (Key Insights)")
  st.write(
      "Analyzed **1,470 employee records** using Python (Pandas, Seaborn) and"
      " Power BI to identify primary drivers of employee turnover (**16.12%"
      " overall attrition**)."
  )

  # प्रोजेक्ट के मुख्य आंकड़ों का विज़ुअल चार्ट
  chart_data = pd.DataFrame({
      "Department": ["Sales", "Laboratory / R&D", "Human Resources"],
      "Attrition Rate (%)": [20.6, 13.8, 19.0],
  }).set_index("Department")

  st.bar_chart(chart_data, color="#00D4FF")
  st.info(
      "💡 **Business Recommendation:** Implemented targeted salary upgrades"
      " and structured mentorship programs for employees with <5 years of"
      " tenure."
  )