import streamlit as st
import numpy as np
import joblib
import tensorflow as tf

# Load models
model_lvl = tf.keras.models.load_model("stress_lvl_model.h5.keras")
scaler_lvl = joblib.load("scaler_lvl.pkl")


# Burmese unicode support
st.set_page_config(page_title="Student Stress Prediction", page_icon="🎓", layout="wide")

st.title("🎓 Student Stress Prediction System")
st.title("ကျောင်းသား စိတ်ဖိစီးမှု ခန့်မှန်းမှု စနစ်")

st.write("Enter student details below:")
st.write("ကျောင်းသား အချက်အလက်များ ထည့်သွင်းပါ:")

# Input fields centered
anxiety = st.slider("Anxiety Level / စိုးရိမ်ပူပန်မှု အဆင့်", 1, 16, 14)
depression = st.slider("Depression Level / စိတ်ဓာတ်ကျခြင်း အဆင့်", 1, 15, 11)
sleep = st.slider("Sleep Quality / အိပ်စက်မှု အရည်အသွေး", 1, 5, 2, 
                  help="1 = Very Poor / အလွန်ညံ့ | 5 = Excellent / အလွန်ကောင်း")
headache = st.slider("Headache Frequency / ခေါင်းကိုက်ခြင်း အကြိမ်ရေ", 1, 5, 2,
                    help="1 = Never / ဘယ်တော့မှ | 5 = Very Often / အလွန်မကြာခဏ")
living = st.slider("Living Conditions / နေထိုင်မှု အခြေအနေ", 1, 5, 3,
                  help="1 = Very Poor / အလွန်ညံ့ | 5 = Excellent / အလွန်ကောင်း")
noise = st.slider("Noise Level / ဆူညံသံ အဆင့်", 1, 5, 2,
                 help="1 = Very Quiet / အလွန်တိတ်ဆိတ် | 5 = Very Noisy / အလွန်ဆူညံ")
study_load = st.slider("Study Load / ပညာသင်ကြား ဝန်ထုပ်ဝန်ပိုး", 1, 5, 2,
                      help="1 = Very Light / အလွန်ပေါ့ | 5 = Very Heavy / အလွန်လေး")
academic = st.slider("Academic Performance Confidence / ပညာရေး စွမ်းဆောင်ရည် ယုံကြည်မှု", 1, 5, 3,
                    help="1 = Very Low / အလွန်နည်း | 5 = Very High / အလွန်မြင့်")

# Prediction button
if st.button("🔮 Predict Stress Profile / စိတ်ဖိစီးမှု အဆင့်ကို ခန့်မှန်းမည်"):

    input_data = np.array([[anxiety, depression, sleep, headache,
                            living, noise, study_load, academic]])

    # Scale separately
    input_lvl = scaler_lvl.transform(input_data)
    

    # Predict
    lvl_pred = model_lvl.predict(input_lvl, verbose=0)
    

    lvl_class = np.argmax(lvl_pred)
    

    # Display results
    st.markdown("---")
    st.subheader("🔎 Prediction Result / ခန့်မှန်းမှု ရလဒ်")
    
    # Stress level with color coding
    level_colors = {0: "🟢", 1: "🟡", 2: "🔴"}
    level_names = {
        0: "Low Stress / စိတ်ဖိစီးမှု နည်းပါးသည်",
        1: "Moderate Stress / အလယ်အလတ် စိတ်ဖိစီးမှု",
        2: "High Stress / စိတ်ဖိစီးမှု များပြားသည်"
    }
    
    st.metric("Stress Level", f"{level_colors.get(lvl_class, '⚪')} {lvl_class}", 
             delta=level_names.get(lvl_class, ""))
    
    
    st.markdown("---")
    st.subheader("💡 Personalized Suggestions")
    
    suggestions = []
    
    
    if lvl_class == 2:  
        suggestions.append("⚠️ **High stress detected:** Consider taking immediate steps to reduce your stress.")
        suggestions.append("🛌 **Prioritize sleep:** Aim for 7-8 hours of quality sleep each night.")
        suggestions.append("🎵 **Relaxing activities:** Engage in hobbies or activities that bring you joy.")
        
    elif lvl_class == 1:  
        suggestions.append("⚡ **Moderate stress:** Take preventive measures to avoid it escalating.")
        suggestions.append("📖 **Time management:** Review your schedule and prioritize important tasks.")
    
    
    if sleep <= 2:
        suggestions.append("😴 **Improve sleep quality:** Poor sleep increases stress. Create a bedtime routine and avoid screens before sleep.")
    
    if anxiety >= 14 or depression >= 13:
        suggestions.append("🧠 **Mental health support:** High anxiety/depression levels detected. Consider professional counseling.")
    
    if headache >= 4:
        suggestions.append("💊 **Frequent headaches:** Stay hydrated, take regular breaks, and consider seeing a doctor if persistent.")
    
    if study_load >= 4:
        suggestions.append("📚 **Heavy study load:** Break tasks into smaller chunks and use the Pomodoro technique (25 min work, 5 min break).")
    
    if noise >= 4:
        suggestions.append("🔇 **High noise levels:** Use noise-canceling headphones or find quieter study spaces.")
    
    if living <= 2:
        suggestions.append("🏠 **Poor living conditions:** Try to improve your study environment or seek campus resources for support.")
    
    if academic <= 2:
        suggestions.append("📈 **Low academic confidence:** Meet with professors, join study groups, and celebrate small improvements.")
    
    
    for suggestion in suggestions:
        st.markdown(suggestion)
    
    
    st.markdown("---")
    st.info("🆘 **Need immediate help?**\n\n"
           "If you're experiencing a mental health crisis, please contact:\n\n"
           "- Campus Counseling Center\n"
           "- National Mental Health Hotline\n"
           "- Trusted friend or family member")
