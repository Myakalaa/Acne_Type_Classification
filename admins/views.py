from django.shortcuts import render, redirect
from django.contrib import messages
from users.forms import UserRegistrationForm
from users.models import UserRegistrationModel

# Create your views here.

def AdminLogin(request):
    if request.method == 'POST':
        username = request.POST['login_id']
        pswd = request.POST['password']
        if username == 'admin' and pswd == 'admin':
            request.session['role'] = 'admin'
            messages.success(request, 'Welcome Admin! System access granted.')
            return redirect('AdminHome') 
        messages.error(request, 'Invalid Admin Credentials')
        return redirect('UserLogin') # Note: AdminLogin is now part of the unified login or dedicated page    
    return render(request, 'AdminLogin.html')

def AdminHome(request):
    return render(request, 'admins/AdminHome.html',{})

def RegisterUsersView(request):
    data = UserRegistrationModel.objects.all()
    return render(request,'admins/viewregisterusers.html',{'data':data})

def ActivaUsers(request):
    if request.method == 'GET':
        id = request.GET.get('uid')
        status = 'activated'
        UserRegistrationModel.objects.filter(id=id).update(status=status)
        messages.success(request, 'User Activated Successfully')
        return redirect('RegisterUsersView')

def DeactivateUsers(request):
    if request.method == 'GET':
        id = request.GET.get('uid')
        status = 'deactivated'
        UserRegistrationModel.objects.filter(id=id).update(status=status)
        messages.success(request, 'User Deactivated Successfully')
        return redirect('RegisterUsersView')

def DeleteUsers(request):
    if request.method == 'GET':
        id = request.GET.get('uid')
        UserRegistrationModel.objects.filter(id=id).delete()
        messages.success(request, 'User Deleted Successfully')
        return redirect('RegisterUsersView')


def EditUser(request):
    uid = request.GET.get('uid')
    user_obj = UserRegistrationModel.objects.get(id=uid)
    if request.method == 'POST':
        # Create a copy of POST data to modify it
        post_data = request.POST.copy()
        
        # If password is not provided, use the existing one
        if not post_data.get('password'):
            post_data['password'] = user_obj.password
            
        form = UserRegistrationForm(post_data, instance=user_obj)
        form.fields['loginid'].widget.attrs['readonly'] = True
        form.fields['last_login'].widget.attrs['readonly'] = True

        if form.is_valid():
            form.save()
            messages.success(request, f'Details for {user_obj.name} updated successfully.')
            return redirect('RegisterUsersView')
        else:
            messages.error(request, 'Please correct the errors below.')
    else:
        form = UserRegistrationForm(instance=user_obj)
        form.fields['loginid'].widget.attrs['readonly'] = True
        form.fields['last_login'].widget.attrs['readonly'] = True
        # Set password to render value so it stays the same if not edited
        form.fields['password'].widget.render_value = True
        form.fields['password'].required = False
        form.fields['password'].help_text = "Leave blank to keep the current password."

    
    return render(request, 'admins/edit_user.html', {'form': form, 'user': user_obj})