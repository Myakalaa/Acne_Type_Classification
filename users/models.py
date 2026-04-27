from django.db import models

# Create your models here.
class UserRegistrationModel(models.Model):
    name = models.CharField(max_length=100)
    loginid = models.CharField(unique=True, max_length=100)
    password = models.CharField(max_length=100)
    mobile = models.CharField(unique=True, max_length=100)
    email = models.CharField(unique=True, max_length=100)
    locality = models.CharField(max_length=100)
    address = models.CharField(max_length=1000)
    city = models.CharField(max_length=100)
    state = models.CharField(max_length=100)
    status = models.CharField(max_length=100)
    last_login = models.DateTimeField(null=True, blank=True)

    def __str__(self):
        return self.loginid

    class Meta:
        db_table = 'UserRegistrations'

class AcnePredictionModel(models.Model):
    user = models.ForeignKey(UserRegistrationModel, on_delete=models.CASCADE)
    image = models.ImageField(upload_to='prediction_images/')
    
    # 🔥 NEW FIELD (for boxed output image)
    annotated_image = models.ImageField(upload_to='prediction_images/', null=True, blank=True)

    result = models.CharField(max_length=100)
    model_name = models.CharField(max_length=100, null=True, blank=True)
    timestamp = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = 'AcnePredictions'
