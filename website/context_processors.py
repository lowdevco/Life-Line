def role(request):
    user = request.user
    return {
        'is_rescuer': user.is_authenticated and user.groups.filter(name='rescue').exists(),
    }
