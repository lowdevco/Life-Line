import csv
from functools import lru_cache, wraps
from pathlib import Path

import numpy as np
from PIL import Image

from django.contrib.auth import authenticate, login as auth_login, logout
from django.contrib.auth.decorators import login_required
from django.contrib.auth.models import Group, User
from django.db.models import Sum
from django.shortcuts import get_object_or_404, redirect, render

from .models import Disaster, Hospital, RescueTask, Resource, Village

DATA_DIR = Path(__file__).resolve().parent / 'data'
MODEL_PATH = Path(__file__).resolve().parent / 'ml_models' / 'disaster_damage_model.keras'
DAMAGE_CLASSES = ['destroyed', 'major_damage', 'minor_damage', 'no_damage']


def _is_rescuer(user):
    return user.is_authenticated and user.groups.filter(name='rescue').exists()


def _is_admin(user):
    return user.is_authenticated and (
        user.is_superuser or user.groups.filter(name='admin').exists()
    )


def _dashboard_for_user(user):
    return 'rescue_dashboard' if _is_rescuer(user) else 'dashboard'


def _parse_int(value, default=0):
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return default


def _load_csv_rows(filename):
    csv_path = DATA_DIR / filename
    with open(csv_path, 'r', newline='', encoding='utf-8-sig') as file:
        return list(csv.DictReader(file))


def admin_required(view_func):
    @wraps(view_func)
    @login_required(login_url='login')
    def _wrapped(request, *args, **kwargs):
        if not _is_admin(request.user):
            return redirect('rescue_dashboard')
        return view_func(request, *args, **kwargs)
    return _wrapped


def rescuer_required(view_func):
    @wraps(view_func)
    @login_required(login_url='login')
    def _wrapped(request, *args, **kwargs):
        if not (_is_rescuer(request.user) or request.user.is_superuser):
            return redirect('dashboard')
        return view_func(request, *args, **kwargs)
    return _wrapped


def signup(request):
    if request.method == 'POST':
        fullname = request.POST.get('fullname', '').strip()
        username = request.POST.get('username', '').strip()
        password = request.POST.get('password', '')
        confirm_password = request.POST.get('confirm_password', '')

        if not username or not password:
            return render(request, 'register.html', {
                'error': 'Username and password are required.'
            })

        if confirm_password and password != confirm_password:
            return render(request, 'register.html', {
                'error': 'Passwords do not match.'
            })

        if User.objects.filter(username=username).exists():
            return render(request, 'register.html', {
                'error': 'Username already exists.'
            })

        user = User.objects.create_user(
            username=username,
            password=password,
            first_name=fullname,
        )
        role = (
            'rescue'
            if request.POST.get('role', 'rescue').strip().lower() == 'rescue'
            else 'admin'
        )
        group, _ = Group.objects.get_or_create(name=role)
        user.groups.add(group)

        return render(request, 'login.html', {
            'message': 'User created successfully. Please log in.'
        })

    return render(request, 'register.html')


def user_login(request):
    if request.method == 'POST':
        username = request.POST.get('username', '').strip()
        password = request.POST.get('password', '')

        user = authenticate(request, username=username, password=password)
        if user is not None:
            auth_login(request, user)
            return redirect(_dashboard_for_user(user))

        return render(request, 'login.html', {
            'error': 'Invalid username or password.'
        })

    return render(request, 'login.html')


def user_logout(request):
    logout(request)
    return render(request, 'login.html', {
        'message': 'Logged out successfully.'
    })


def index(request):
    return render(request, 'welcome.html')


@admin_required
def dashboard(request):
    total_injured = Village.objects.aggregate(total=Sum('injured_people'))['total'] or 0
    return render(request, 'dashboard.html', {
        'total_disasters': Disaster.objects.count(),
        'total_villages': Village.objects.count(),
        'total_injured': total_injured,
        'total_resources': Resource.objects.count(),
    })


@admin_required
def disaster(request):
    if request.method == 'POST':
        Disaster.objects.create(
            disaster_type=request.POST.get('disaster_type', '').strip(),
            date=request.POST.get('date'),
            location=request.POST.get('location', '').strip(),
            severity=request.POST.get('severity', 'Medium').strip(),
            description=request.POST.get('description', '').strip(),
        )
        return redirect('success')

    return render(request, 'disaster.html')


@admin_required
def village(request):
    if request.method == 'POST':
        Village.objects.create(
            village_name=request.POST.get('village_name', '').strip(),
            district=request.POST.get('district', '').strip(),
            population=_parse_int(request.POST.get('population')),
            injured_people=_parse_int(request.POST.get('injured_people')),
            children=_parse_int(request.POST.get('children')),
            elderly_people=_parse_int(request.POST.get('elderly_people')),
            road_condition=request.POST.get('road_condition', 'Good'),
            hospital_availability=request.POST.get('hospital_availability', 'Available'),
            available_resources=request.POST.get('available_resources', '').strip(),
        )
        return redirect('villages')

    return render(request, 'village.html')


@admin_required
def villages(request):
    return render(request, 'villages.html', {
        'villages': Village.objects.all().order_by('-id'),
    })


@admin_required
def edit_village(request, village_id):
    village_obj = get_object_or_404(Village, id=village_id)

    if request.method == 'POST':
        village_obj.village_name = request.POST.get('village_name', '').strip()
        village_obj.district = request.POST.get('district', '').strip()
        village_obj.population = _parse_int(request.POST.get('population'))
        village_obj.injured_people = _parse_int(request.POST.get('injured_people'))
        village_obj.children = _parse_int(request.POST.get('children'))
        village_obj.elderly_people = _parse_int(request.POST.get('elderly_people'))
        village_obj.road_condition = request.POST.get('road_condition', 'Good')
        village_obj.hospital_availability = request.POST.get('hospital_availability', 'Available')
        village_obj.available_resources = request.POST.get('available_resources', '').strip()
        village_obj.save()
        return redirect('villages')

    return render(request, 'edit_village.html', {'village': village_obj})


@admin_required
def hospital(request):
    if request.method == 'POST':
        Hospital.objects.create(
            hospital_name=request.POST.get('hospital_name', '').strip(),
            location=request.POST.get('location', '').strip(),
            available_beds=_parse_int(request.POST.get('available_beds')),
            emergency_facilities=request.POST.get('emergency_facilities', '').strip(),
            contact_number=request.POST.get('contact_number', '').strip(),
        )
        return redirect('dashboard')

    return render(request, 'hospital.html')


@admin_required
def resource(request):
    if request.method == 'POST':
        Resource.objects.create(
            resource_name=request.POST.get('resource_name', '').strip(),
            quantity=_parse_int(request.POST.get('quantity')),
            location=request.POST.get('location', '').strip(),
            availability=request.POST.get('availability', 'Available'),
        )
        return redirect('resources')

    return render(request, 'resource.html')


@admin_required
def resources(request):
    return render(request, 'resources.html', {
        'resources': Resource.objects.all().order_by('-id'),
    })


@admin_required
def edit_resource(request, resource_id):
    resource_obj = get_object_or_404(Resource, id=resource_id)

    if request.method == 'POST':
        resource_obj.resource_name = request.POST.get('resource_name', '').strip()
        resource_obj.quantity = _parse_int(request.POST.get('quantity'))
        resource_obj.location = request.POST.get('location', '').strip()
        resource_obj.availability = request.POST.get('availability', 'Available')
        resource_obj.save()
        return redirect('resources')

    return render(request, 'edit_resource.html', {'resource': resource_obj})


@admin_required
def delete_resource(request, resource_id):
    if request.method == 'POST':
        Resource.objects.filter(id=resource_id).delete()
    return redirect('resources')


@admin_required
def assign_task(request):
    if request.method == 'POST':
        RescueTask.objects.create(
            village_name=request.POST.get('village_name', '').strip(),
            task_description=request.POST.get('task_description', '').strip(),
            priority=request.POST.get('priority', 'Medium').strip(),
            assigned_team=request.POST.get('assigned_team', 'rescue').strip(),
        )
        return redirect('dashboard')

    return render(request, 'assign_task.html')


@admin_required
def success(request):
    return render(request, 'success.html')


@admin_required
def village_success(request):
    return render(request, 'village_success.html')


@rescuer_required
def rescue_dashboard(request):
    return render(request, 'rescue_dashboard.html')


@rescuer_required
def rescue_disasters(request):
    return render(request, 'rescue_disasters.html', {
        'disasters': Disaster.objects.all().order_by('-id'),
    })


@rescuer_required
def rescue_villages(request):
    return render(request, 'rescue_villages.html', {
        'villages': Village.objects.all().order_by('-id'),
    })


@rescuer_required
def rescue_tasks(request):
    if request.method == 'POST':
        task_id = request.POST.get('task_id')
        new_status = request.POST.get('task_status')
        if task_id and new_status in ('Pending', 'In Progress', 'Completed'):
            RescueTask.objects.filter(id=task_id).update(status=new_status)
        return redirect('rescue_tasks')

    return render(request, 'rescue_tasks.html', {
        'tasks': RescueTask.objects.all().order_by('-id'),
    })


@lru_cache(maxsize=1)
def load_damage_model():
    import tensorflow as tf
    return tf.keras.models.load_model(MODEL_PATH)


@login_required(login_url='login')
def damage_prediction(request):
    context = {}

    if request.method == 'POST':
        uploaded_file = request.FILES.get('image')
        if not uploaded_file:
            context['error'] = 'Please upload an image.'
            return render(request, 'damage_prediction.html', context)

        try:
            image = Image.open(uploaded_file).convert('RGB').resize((224, 224))
            image_array = np.expand_dims(np.array(image, dtype=np.float32), axis=0)
            model = load_damage_model()
            predictions = model.predict(image_array, verbose=0)[0]

            predicted_index = int(np.argmax(predictions))
            context['result'] = DAMAGE_CLASSES[predicted_index]
            context['confidence'] = round(float(predictions[predicted_index]) * 100, 2)
            context['probabilities'] = {
                DAMAGE_CLASSES[i]: round(float(predictions[i]) * 100, 2)
                for i in range(len(DAMAGE_CLASSES))
            }
        except ImportError:
            context['error'] = 'TensorFlow is not installed in this environment.'
        except Exception:
            context['error'] = 'Unable to process this image. Please upload a valid image and try again.'

    return render(request, 'damage_prediction.html', context)


@login_required(login_url='login')
def road_accessibility(request):
    context = {}
    try:
        roads = _load_csv_rows('road_accessibility_output.csv')
        context['roads'] = roads
        context['total_roads'] = len(roads)
        context['blocked_count'] = sum(1 for r in roads if r.get('Accessibility') == 'Blocked')
        context['restricted_count'] = sum(1 for r in roads if r.get('Accessibility') == 'Restricted')
        context['open_count'] = sum(1 for r in roads if r.get('Accessibility') == 'Open')
    except FileNotFoundError:
        context['error'] = 'Road accessibility CSV file not found in website/data/.'
    except Exception:
        context['error'] = 'Unable to load road accessibility data.'

    return render(request, 'road_accessibility.html', context)


@login_required(login_url='login')
def village_priority(request):
    context = {}
    try:
        village_rows = _load_csv_rows('village_priority_output.csv')
        context['villages'] = village_rows
        context['total_villages'] = len(village_rows)
    except FileNotFoundError:
        context['error'] = 'Village priority CSV file not found in website/data/.'
    except Exception:
        context['error'] = 'Unable to load village priority data.'

    return render(request, 'village_priority.html', context)


@login_required(login_url='login')
def route_optimization(request):
    context = {}
    try:
        routes = _load_csv_rows('deap_routes_output.csv')
        context['routes'] = routes
        context['total_routes'] = len(routes)
    except FileNotFoundError:
        context['error'] = 'Route optimization CSV file not found in website/data/.'
    except Exception:
        context['error'] = 'Unable to load route optimization data.'

    return render(request, 'route_optimization.html', context)
