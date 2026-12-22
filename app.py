from pathlib import Path
import joblib, pandas as pd, streamlit as st

ROOT=Path(__file__).resolve().parent
MODEL_PATH=ROOT/'models'/'purchase_model.joblib'
st.set_page_config(page_title='Shopper Purchase Decision Support',page_icon='🛍️',layout='wide')
st.title('🛍️ Online Shopper Purchase Prediction')
st.write('A student decision-support prototype that estimates whether an online session is likely to end in a purchase.')
st.warning('Educational prototype only. It is not a reliable probability or a basis for high-impact decisions. The input fields describe a completed/current session and may not be available early enough for real-time intervention.')
if not MODEL_PATH.exists():
    st.error('Trained model not found. Run: python src/train.py'); st.stop()
bundle=joblib.load(MODEL_PATH)
st.caption(f"Selected validation model: {bundle['model_name']} | Decision threshold: {bundle['threshold']:.3f}")
st.subheader('Enter session information')
with st.form('session'):
    c1,c2,c3=st.columns(3)
    with c1:
        admin=st.number_input('Administrative pages',0,100,2)
        admin_d=st.number_input('Administrative duration (seconds)',0.0,10000.0,50.0)
        info=st.number_input('Informational pages',0,100,1)
        info_d=st.number_input('Informational duration (seconds)',0.0,10000.0,20.0)
        product=st.number_input('Product-related pages',0,500,10)
        product_d=st.number_input('Product-related duration (seconds)',0.0,50000.0,500.0)
    with c2:
        bounce=st.number_input('Bounce rate',0.0,1.0,0.02,0.01)
        exit_rate=st.number_input('Exit rate',0.0,1.0,0.04,0.01)
        page_value=st.number_input('Page value',0.0,1000.0,5.0)
        special=st.selectbox('Special day closeness',[0.0,0.2,0.4,0.6,0.8,1.0])
        month=st.selectbox('Month',['Jan','Feb','Mar','Apr','May','June','Jul','Aug','Sep','Oct','Nov','Dec'],index=9)
        visitor=st.selectbox('Visitor type',['Returning_Visitor','New_Visitor','Other'])
    with c3:
        os=st.selectbox('Operating system',list(range(1,9)),index=1)
        browser=st.selectbox('Browser',list(range(1,14)),index=1)
        region=st.selectbox('Region',list(range(1,10)),index=0)
        traffic=st.selectbox('Traffic type',list(range(1,21)),index=2)
        weekend=st.selectbox('Weekend visit?',[False,True])
    submitted=st.form_submit_button('Predict purchase intention',type='primary')
if submitted:
    row=pd.DataFrame([{
      'Administrative':admin,'Administrative_Duration':admin_d,'Informational':info,
      'Informational_Duration':info_d,'ProductRelated':product,'ProductRelated_Duration':product_d,
      'BounceRates':bounce,'ExitRates':exit_rate,'PageValues':page_value,'SpecialDay':special,
      'Month':month,'OperatingSystems':os,'Browser':browser,'Region':region,'TrafficType':traffic,
      'VisitorType':visitor,'Weekend':weekend
    }])[bundle['feature_columns']]
    transformed=bundle['preprocessor'].transform(row)
    score=float(bundle['model'].predict_proba(transformed)[0,1])
    pred=score>=bundle['threshold']
    if pred: st.success('Prediction: Purchase likely (Yes)')
    else: st.info('Prediction: Purchase not likely (No)')
    st.metric('Model score (uncalibrated)',f'{score:.1%}')
    st.caption('The displayed score is not guaranteed to be a calibrated probability. The decision uses the threshold selected on the validation set.')
