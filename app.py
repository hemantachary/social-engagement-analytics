import pandas as pd
import numpy as np
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from scipy.stats import ttest_ind
st.title("Data-Driven Social Engagement Initiative")
st.warning("Demonstration uses synthetic data. Results are not real social-media evidence.")
d=pd.read_csv("data/content_data.csv")
c=pd.read_csv("data/comments_data.csv")
d["viral_score"]=100*(d.likes+3*d.shares+2*d.saves)/d.views
c["label"]=np.where(c.comment.str.contains("same|relatable|struggle",case=False),"Relatable","Neutral")
d=d.merge(c.assign(relatable=c.label.eq("Relatable")).groupby("post_id").relatable.mean(),on="post_id")
st.header("Performance and sentiment")
st.dataframe(d)
st.bar_chart(d.groupby("topic")[["viral_score","relatable"]].mean())
st.header("Virality prediction")
features=["length_seconds","format","hook","time","topic"]
X=pd.get_dummies(d[features]); y=d.viral_score
xt,xv,yt,yv=train_test_split(X,y,random_state=42)
model=RandomForestRegressor(random_state=42).fit(xt,yt)
st.write("Held-out MAE:",mean_absolute_error(yv,model.predict(xv)))
st.write("Baseline uses simulated metadata available before publication. No causal claims or calibrated probabilities.")
st.header("A/B testing")
for col in ["format","hook","time"]:
    a,b=[g.viral_score for _,g in d.groupby(col)]
    st.write(col,ttest_ind(a,b,equal_var=False))
st.header("Recommendations (exploratory)")
st.dataframe(d.groupby(["topic","format","hook","time"]).viral_score.mean().sort_values(ascending=False).head(10))
st.header("Trend proxy (synthetic, not external hashtags)")
series=d.set_index("post_id").viral_score.sort_index()
st.line_chart(pd.DataFrame({"rolling_mean":series.rolling(10).mean()}))
st.write("Next-period baseline (mean of last 10 posts):",series.tail(10).mean())
st.header("External keyword trends")
upload=st.file_uploader("Optional authorized CSV with date, keyword, interest",type="csv")
if upload:
    trends=pd.read_csv(upload)
    if {"date","keyword","interest"}.issubset(trends.columns):
        st.line_chart(trends.pivot_table(index="date",columns="keyword",values="interest"))
    else:
        st.error("Required columns: date, keyword, interest")
