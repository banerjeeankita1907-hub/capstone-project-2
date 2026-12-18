import streamlit as st
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

FEATURES = ["attendance_pct", "study_hours_per_week", "assignment_avg_pct", "quiz_avg_pct", "previous_gpa_10", "lms_activity_score_10"]
st.set_page_config(page_title="EarlyTrack | Academic Early Warning", page_icon="🎓", layout="wide")
st.markdown("""
<style>
.stApp{background:#f6f8fc}.block-container{max-width:1180px;padding-top:2rem}
.hero{background:linear-gradient(115deg,#14213d,#274c77);padding:1.5rem 1.7rem;border-radius:18px;color:white;margin-bottom:1rem}
.hero h1{font-size:2.3rem;color:white;margin:0}.hero p{color:#e7effa;margin:.25rem 0}
.warning{background:#fff4d6;border-left:5px solid #d69b39;padding:1rem;border-radius:9px;margin:1rem 0;color:#493711}
div[data-testid="stMetric"]{background:white;border:1px solid #e6eaf0;padding:1rem;border-radius:12px}
</style>
<div class="hero"><h1>🎓 EarlyTrack</h1><p>Student Academic Risk Prediction & Early-Warning System</p></div>
<div class="warning"><b>Research prototype — synthetic data only.</b> This app generates demonstration records, not actual student records. It has not been validated on real students. Scores are uncalibrated and are <b>not</b> probabilities of failure. Educational demonstration only; never use for grading, ranking, admissions, scholarships, discipline, or any consequential decision. Human oversight is essential.</div>
""",unsafe_allow_html=True)

@st.cache_resource
def train_models():
    rng=np.random.default_rng(42); n=1500
    attendance=np.clip(rng.normal(79,12,n),35,100)
    study=np.clip(rng.gamma(2.3,2.4,n),.2,25)
    assignment=np.clip(.42*attendance+.9*study+rng.normal(28,11,n),0,100)
    quiz=np.clip(.36*attendance+1.5*study+.23*assignment+rng.normal(8,12,n),0,100)
    gpa=np.clip(.035*attendance+.018*assignment+.016*quiz+rng.normal(3.1,.9,n),0,10)
    lms=np.clip(1.8+.075*study+.025*assignment+rng.normal(0,1.3,n),0,10)
    signal=.055*(70-attendance)+.045*(65-assignment)+.04*(60-quiz)+.6*(6.5-gpa)+.17*(5-study)+.1*(4-lms)+rng.normal(0,1.8,n)
    prob=1/(1+np.exp(-signal)); risk=(rng.random(n)<prob).astype(int)
    df=pd.DataFrame({"attendance_pct":attendance,"study_hours_per_week":study,"assignment_avg_pct":assignment,"quiz_avg_pct":quiz,"previous_gpa_10":gpa,"lms_activity_score_10":lms,"at_risk":risk})
    Xtr,Xte,ytr,yte=train_test_split(df[FEATURES],df.at_risk,test_size=.2,random_state=42,stratify=df.at_risk)
    models={"Logistic Regression":Pipeline([("scale",StandardScaler()),("model",LogisticRegression(max_iter=1500,class_weight="balanced",random_state=42))]),"Random Forest":RandomForestClassifier(n_estimators=300,max_depth=8,min_samples_leaf=4,class_weight="balanced",random_state=42,n_jobs=-1)}
    metrics={}
    for name,m in models.items():
        m.fit(Xtr,ytr); p=m.predict(Xte); s=m.predict_proba(Xte)[:,1]
        metrics[name]={"Accuracy":accuracy_score(yte,p),"Precision":precision_score(yte,p,zero_division=0),"Recall":recall_score(yte,p,zero_division=0),"F1-score":f1_score(yte,p,zero_division=0),"ROC-AUC":roc_auc_score(yte,s),"Confusion matrix":confusion_matrix(yte,p)}
    best=max(metrics,key=lambda k:metrics[k]["F1-score"])
    return df,models,metrics,best,len(Xtr),len(Xte)

with st.spinner("Training demonstration models on generated data…"):
    data,models,metrics,best,train_n,test_n=train_models()
model=models["Logistic Regression"]
with st.sidebar:
    st.title("EarlyTrack"); st.caption("CSDA Capstone II")
    st.write("1,500 generated records"); st.write(f"{train_n:,} training · {test_n:,} test")
    st.write("Six learning indicators"); st.divider()
    st.caption("No personal identifiers are requested.")
individual,batch,evaluation=st.tabs(["Individual demo","Batch CSV demo","Model evaluation"])
with individual:
    st.subheader("Assess a fictional learning profile")
    st.caption("Use illustrative values only. Do not enter personal or identifiable data.")
    with st.form("profile"):
        c1,c2,c3=st.columns(3)
        with c1: attendance=st.slider("Attendance (%)",0,100,78); study=st.slider("Study hours/week",0.,30.,8.,.5)
        with c2: assignment=st.slider("Assignment average (%)",0,100,70); quiz=st.slider("Quiz average (%)",0,100,65)
        with c3: gpa=st.slider("Previous GPA (out of 10)",0.,10.,7.,.1); lms=st.slider("LMS activity (out of 10)",0.,10.,5.,.1)
        submit=st.form_submit_button("Analyse fictional profile",type="primary",use_container_width=True)
    if submit:
        row=pd.DataFrame([[attendance,study,assignment,quiz,gpa,lms]],columns=FEATURES)
        flag=int(model.predict(row)[0]); score=float(model.predict_proba(row)[0,1])
        a,b=st.columns([1,2])
        a.metric("Uncalibrated model score",f"{score:.1%}"); a.caption("Not a probability of failure.")
        if flag: b.warning("Prototype flag: a human review may be worth considering.")
        else: b.success("This sample was not flagged by the prototype.")
        b.write("Possible follow-up: discuss learning barriers, review course-specific patterns, and offer support. Never act on this output alone.")
with batch:
    st.subheader("Batch CSV demonstration")
    st.write("Required columns: "+", ".join(FEATURES))
    st.info("Upload fictional data only. Do not upload identifiable or sensitive student records.")
    st.download_button("Download sample CSV",data[FEATURES].head(10).to_csv(index=False).encode(),"earlytrack_sample.csv","text/csv")
    upload=st.file_uploader("Choose CSV",type=["csv"])
    if upload:
        try:
            frame=pd.read_csv(upload); missing=[c for c in FEATURES if c not in frame]
            if missing: st.error("Missing columns: "+", ".join(missing))
            else:
                X=frame[FEATURES].apply(pd.to_numeric,errors="coerce")
                if X.isna().any().any(): st.error("Required columns contain blank or non-numeric values.")
                elif ((X.attendance_pct<0)|(X.attendance_pct>100)|(X.assignment_avg_pct<0)|(X.assignment_avg_pct>100)|(X.quiz_avg_pct<0)|(X.quiz_avg_pct>100)|(X.previous_gpa_10<0)|(X.previous_gpa_10>10)|(X.lms_activity_score_10<0)|(X.lms_activity_score_10>10)|(X.study_hours_per_week<0)).any(): st.error("Values outside valid ranges.")
                else:
                    pred=model.predict(X); scores=model.predict_proba(X)[:,1]; out=frame.copy()
                    out["prototype_flag"]=np.where(pred==1,"Human review may be worth considering","Not flagged by prototype")
                    out["uncalibrated_model_score"]=np.round(scores,4)
                    st.metric("Rows analysed",len(out)); st.dataframe(out,use_container_width=True)
                    st.download_button("Download results CSV",out.to_csv(index=False).encode(),"earlytrack_results.csv","text/csv",type="primary")
        except Exception as e: st.error(f"Could not read CSV: {e}")
with evaluation:
    st.subheader("Synthetic hold-out evaluation")
    st.caption("Metrics are generated-data results, not evidence of performance on real students.")
    lr=metrics["Logistic Regression"]
    cols=st.columns(5)
    for col,key in zip(cols,["Accuracy","Precision","Recall","F1-score","ROC-AUC"]): col.metric(key,f"{lr[key]:.1%}")
    table=pd.DataFrame({n:{k:v for k,v in m.items() if k!="Confusion matrix"} for n,m in metrics.items()}).T
    st.dataframe(table.style.format("{:.1%}"),use_container_width=True); st.bar_chart(table.T)
    st.write(f"Selected model by synthetic F1-score: **{best}**")
    st.write("Logistic Regression confusion matrix")
    st.dataframe(pd.DataFrame(lr["Confusion matrix"],index=["Actual not-at-risk","Actual at-risk"],columns=["Predicted not-at-risk","Predicted at-risk"]))
    st.bar_chart(data.at_risk.value_counts().rename(index={0:"Not at-risk",1:"At-risk"}))
    st.download_button("Download synthetic dataset",data.to_csv(index=False).encode(),"earlytrack_synthetic_dataset.csv","text/csv")
st.divider(); st.caption("EarlyTrack · CSDA Capstone II · Synthetic data only · Human oversight required")
