import cv2
import os
import numpy as np
import face_recognition as fr
import numpy as np
import streamlit as st
import pyttsx3


family=['parvati.jpg','sheeba.jpg','prakash.jpg','sravan.jpg']
img_px=[]
classnames=[]#either directly give
fam_points=[]
known_encod=[]
for img in family:
    classnames.append(img.split('.')[0])
    imge=cv2.imread(img)
    cvt_img=cv2.cvtColor(imge,cv2.COLOR_BGR2RGB)
    img_px.append(cvt_img)#orgimgappend
    points=fr.face_locations(cvt_img)
    encod=fr.face_encodings(cvt_img, points)[0]#[arr[]] on each loop so avoid it by this [0] but if 2 person in webcam then [arr[],arr[]] at that time its okey but when using single person per frame project no
    known_encod.append(encod)#one person frame means during training above scenario
    fam_points.append(points)

count=0
st.title('FACE RECOGNITION MODULE')
st.write("Press start button to detect   ")
real=st.image([])
if st.button("OPEN",key='open_true'):
    speech = pyttsx3.init()
    video=cv2.VideoCapture(0)
    while True:
        succ,frame=video.read()
        if succ:
            cvt_frame=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
            n_point=fr.face_locations(cvt_frame)#(y1,x2,y2,x1)
            n_encode=fr.face_encodings(frame, n_point)
            for unknown_enc,loc in zip(n_encode, n_point):
                y1,x2,y2,x1=loc
                lst_bool=fr.compare_faces(known_encod,unknown_enc)
                lst_dist=fr.face_distance(known_encod, unknown_enc)
                cv2.rectangle(frame,(x1,y1),(x2,y2),(255,0,0),2)
                mindis_index=np.argmin(lst_dist)
                if lst_bool[mindis_index]:
                    name=classnames[mindis_index]
                    person=cv2.putText(frame,name,(x1,x2),cv2.FONT_HERSHEY_COMPLEX,2,(150,0,0),2)
                    st.write(f"Door Opened for {name}!")
                    st.warning('Press CLOSE button to Exit    ')
                else:
                    if count<=5:
                        person=cv2.putText(frame,"UNKNOWN",(x1,x2),cv2.FONT_HERSHEY_COMPLEX,2,(150,0,0),2)
                        st.write("PLEASE TRY AGAIN LATER")
                        speech.say("PLEASE TRY AGAIN LATER")
                        speech.runAndWait()
                        count+=1
                    else:
                        st.warning("TOO MUCH ATTEMPTS")
                        st.write("UNAUTHORISED")
                        speech.say("UNAUTHORISED")
                        speech.runAndWait()
                        break

                real.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), caption="Webcam Frame")
                if cv2.waitKey(1) & st.button('CLOSE',key='close_button')==True:
                      break 
            video.release()
            cv2.destroyAllWindows()
