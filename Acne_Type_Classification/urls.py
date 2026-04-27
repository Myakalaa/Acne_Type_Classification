from django.contrib import admin
from django.urls import path
from . import views as mainView
from admins import views as admins
from users import views as usr
from django.conf import settings
from django.conf.urls.static import static

urlpatterns = [
    path('admin/', admin.site.urls),
    path("", mainView.index, name="index"),
    path("index/", mainView.index, name="index"),
    path("UserLogin/", mainView.UserLogin, name="UserLogin"),
    path("UserRegisterForm/", mainView.UserRegister, name="UserRegisterForm"),

    # Admin views
    path("AdminHome/", admins.AdminHome, name="AdminHome"),
    path('RegisterUsersView/', admins.RegisterUsersView, name='RegisterUsersView'),
    path('ActivaUsers/', admins.ActivaUsers, name='ActivaUsers'),
    path('DeactivateUsers/', admins.DeactivateUsers, name='DeactivateUsers'),
    path('DeleteUsers/', admins.DeleteUsers, name='DeleteUsers'),
    path('EditUser/', admins.EditUser, name='EditUser'),

  

    # User Views
    path("UserRegisterActions/", usr.UserRegisterActions, name="UserRegisterActions"),
    # path("UserLoginCheck/", usr.UserLoginCheck, name="UserLoginCheck"), # Unified login handles this now
    path("UserHome/", usr.UserHome, name="UserHome"),
    path("eda/", usr.eda, name="eda"),
    path("training/", usr.training, name="training"),
    path("live_detection/", usr.live_detection, name="live_detection"),
    path("video_feed/", usr.video_feed, name="video_feed"),
    path("check_camera/", usr.check_camera, name="check_camera"),
    path("capture_prediction/", usr.capture_prediction, name="capture_prediction"),
    path("prediction/", usr.prediction, name="prediction"),
    path("UserHistory/", usr.UserHistory, name="UserHistory"),
    path('upload_live_prediction/', usr.upload_live_prediction, name='upload_live_prediction'),
    path("DeletePrediction/<int:id>/", usr.DeletePrediction, name="DeletePrediction"),
]

if settings.DEBUG:
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)