import streamlit as st
import joblib
model = joblib.load("Titanic_model.pkl")
#st.title("Titanic--Survival--Prediction")
#st.image("image.png", width=400, caption="Titanic Survival Prediction")
st.markdown(
    "<h1 style='text-align:center;'>🚢 Titanic Survival Predictor</h1>",
    unsafe_allow_html=True
)
import base64

def get_base64(file):
    with open(file, "rb") as f:
        return base64.b64encode(f.read()).decode()

img = get_base64("Titanic2.jpg")

st.markdown(
    f"""
    <style>
    .stApp {{
        background-image: url("data:image/jpg;base64,{img}");
        background-size: cover;
    }}
    </style>
    """,
    unsafe_allow_html=True
)
st.write("You whant to know if you would have survived the Titanic disaster? Enter your details below to find out!")
age = st.number_input("Age", min_value=0, max_value=100, value=30)

sex = st.selectbox("Select Gender",["Male","Female"])

Pclass = st.selectbox("Passenger class",[1 , 2, 3])
Fare = st.number_input("Fare", min_value=0.0, max_value=1000.0, value=32.2)

siblings = st.number_input("Number of siblings/spouses aboard", min_value=0, max_value=10, value=0)

embarked = st.selectbox("Port of Embarkation", ["C", "Q", "S"])

parch = st.number_input("Number of parents/children aboard", min_value=0, max_value=10, value=0)

if st.button("Predict"):
    sex_value = 1 if sex == "Male" else 0
    embarked_1 = 1 if embarked == "C" else 0
    embarked_2 = 1 if embarked == "Q" else 0
    embarked_value = [embarked_1, embarked_2]
    features = [[
    Pclass,
    sex_value,
    age,
    siblings,
    parch,
    Fare,
    embarked_1,
    embarked_2
]]  
    prob = model.predict_proba(features)[0][1]

    st.progress(int(prob * 100))

    st.metric(
        "Survival Probability",
        f"{prob*100:.1f}%"
    )
    prediction = model.predict(features)
    if prediction[0] == 1:
        st.success("🎉 Passenger Survived!")
    else:
        st.error("💀 Passenger Did Not Survive")

st.markdown("---")
st.caption(
    "Built by Tejas | Machine Learning + Streamlit Project"
)        