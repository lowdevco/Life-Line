from functools import lru_cache, wraps
from pathlib import Path

import numpy as np
from PIL import Image

from django.contrib.auth import authenticate, login as auth_login, logout
from django.contrib.auth.decorators import login_required
from django.contrib.auth.models import Group, User
from django.db import transaction
from django.db.models import Count, F, Q, Sum
from django.shortcuts import get_object_or_404, redirect, render
from django.utils.dateparse import parse_date

from .analytics import (
    DAMAGE_TO_ROAD, coordinates, dispatch_plan, nearest, road_counts, shortest_route,
    village_priorities,
)
from .models import (
    DAMAGE_LEVELS, ROAD_CONDITIONS, TASK_STATUSES, Disaster, Hospital, RescueTask, Resource, Road,
    Village,
)
from .priority_model import load_model as load_priority_model

MODEL_PATH = Path(__file__).resolve().parent / 'ml_models' / 'disaster_damage_model.keras'
DAMAGE_CLASSES = ['destroyed', 'major_damage', 'minor_damage', 'no_damage']
DAMAGE_VALUES = [value for value, _ in DAMAGE_LEVELS]
STATUS_VALUES = [value for value, _ in TASK_STATUSES]
ROAD_VALUES = [value for value, _ in ROAD_CONDITIONS]


def _is_rescuer(user):
    return user.is_authenticated and user.groups.filter(name='rescue').exists()


def _is_admin(user):
    return user.is_authenticated and (
        user.is_superuser or user.groups.filter(name='admin').exists()
    )


def _dashboard_for_user(user):
    if _is_rescuer(user):
        return 'rescue_dashboard'
    if _is_admin(user):
        return 'dashboard'
    return None


def _no_role(request):
    logout(request)
    return render(request, 'login.html', {
        'error': 'Your account has no role yet. Ask an administrator to add you to a team.'
    })


def _parse_int(value, default=0):
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return default


def _parse_float(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def _parse_coordinate(value, limit):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if -limit <= number <= limit else None


def _parse_date(value):
    try:
        return parse_date(value or '')
    except ValueError:
        return None


def _village_or_none(value):
    return Village.objects.filter(id=_parse_int(value)).first()


def _roads():
    return list(Road.objects.select_related('from_village', 'to_village'))


def _villages():
    return list(Village.objects.select_related('disaster'))


def _map_data(villages, roads, priorities=None, route=None):
    levels = {row['village'].id: row for row in priorities or []}
    depot_ids = set(Resource.objects.filter(availability='Available', quantity__gt=0)
                    .values_list('village_id', flat=True))
    hospital_ids = set(Hospital.objects.values_list('village_id', flat=True))
    points = {v.id: [v.latitude, v.longitude] for v in villages if v.latitude is not None and v.longitude is not None}
    stops = []
    if route and route['legs']:
        stops = [route['legs'][0]['from']] + [leg['to'] for leg in route['legs']]
    return {
        'villages': [
            {
                'name': v.village_name,
                'at': points[v.id],
                'level': levels[v.id]['level'] if v.id in levels else '',
                'score': levels[v.id]['score'] if v.id in levels else None,
                'injured': v.injured_people,
                'damage': v.get_damage_level_display() if v.damage_level else 'Not assessed',
                'depot': v.id in depot_ids,
                'hospital': v.id in hospital_ids,
            }
            for v in villages if v.id in points
        ],
        'roads': [
            {'path': [points[r.from_village_id], points[r.to_village_id]], 'condition': r.condition,
             'label': f'{r.from_village} – {r.to_village}: {r.distance_km} km, {r.condition}'}
            for r in roads if r.from_village_id in points and r.to_village_id in points
        ],
        'route': [points[v.id] for v in stops if v.id in points],
    }


def _rescuers():
    return User.objects.filter(groups__name='rescue', is_active=True).order_by('username')


def admin_required(view_func):
    @wraps(view_func)
    @login_required(login_url='login')
    def _wrapped(request, *args, **kwargs):
        if _is_admin(request.user):
            return view_func(request, *args, **kwargs)
        if _is_rescuer(request.user):
            return redirect('rescue_dashboard')
        return _no_role(request)
    return _wrapped


def rescuer_required(view_func):
    @wraps(view_func)
    @login_required(login_url='login')
    def _wrapped(request, *args, **kwargs):
        if _is_rescuer(request.user) or request.user.is_superuser:
            return view_func(request, *args, **kwargs)
        if _is_admin(request.user):
            return redirect('dashboard')
        return _no_role(request)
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
        group, _ = Group.objects.get_or_create(name='rescue')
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
        if user is None:
            return render(request, 'login.html', {
                'error': 'Invalid username or password.'
            })

        destination = _dashboard_for_user(user)
        if destination is None:
            return render(request, 'login.html', {
                'error': 'Your account has no role yet. Ask an administrator to add you to a team.'
            })
        auth_login(request, user)
        return redirect(destination)

    return render(request, 'login.html')


def user_logout(request):
    logout(request)
    return render(request, 'login.html', {
        'message': 'Logged out successfully.'
    })


def index(request):
    return render(request, 'welcome.html')


def _ai_insights():
    villages = _villages()
    roads = _roads()
    priorities = village_priorities(villages, roads)
    counts = road_counts(roads)
    assessed = [v for v in villages if v.damage_level]
    return {
        'top_priorities': priorities[:5],
        'high_priority_count': sum(1 for row in priorities if row['level'] == 'High'),
        'blocked_roads': counts['Blocked'],
        'restricted_roads': counts['Restricted'],
        'assessment_count': len(assessed),
        'recent_assessments': sorted(assessed, key=lambda v: v.id, reverse=True)[:5],
        'map_data': _map_data(villages, roads, priorities),
    }


def _task_counts(tasks):
    counts = tasks.aggregate(
        pending=Count('id', filter=Q(status='Pending')),
        in_progress=Count('id', filter=Q(status='In Progress')),
        completed=Count('id', filter=Q(status='Completed')),
    )
    return {f'tasks_{key}': value for key, value in counts.items()}


@admin_required
def dashboard(request):
    total_injured = Village.objects.aggregate(total=Sum('injured_people'))['total'] or 0
    return render(request, 'dashboard.html', {
        'total_disasters': Disaster.objects.count(),
        'total_villages': Village.objects.count(),
        'total_injured': total_injured,
        'total_resources': Resource.objects.count(),
        'show_tasks': True,
        **_task_counts(RescueTask.objects.all()),
        **_ai_insights(),
    })


@admin_required
def disaster(request):
    if request.method == 'POST':
        disaster_type = request.POST.get('disaster_type', '').strip()
        date = _parse_date(request.POST.get('date'))
        location = request.POST.get('location', '').strip()
        if not (disaster_type and date and location):
            return render(request, 'disaster.html', {
                'error': 'Disaster type, a valid date and location are required.'
            })
        Disaster.objects.create(
            disaster_type=disaster_type,
            date=date,
            location=location,
            severity=request.POST.get('severity', '').strip() or 'Medium',
            description=request.POST.get('description', '').strip(),
        )
        return redirect('disasters')

    return render(request, 'disaster.html')


@admin_required
def disasters(request):
    return render(request, 'disasters.html', {
        'disasters': Disaster.objects.annotate(
            village_count=Count('villages', distinct=True),
            open_tasks=Count('tasks', filter=~Q(tasks__status='Completed'), distinct=True),
        ).order_by('-date', '-id'),
    })


def _save_village(request, village_obj):
    name = request.POST.get('village_name', '').strip()
    district = request.POST.get('district', '').strip()
    if not (name and district):
        return 'Village name and district are required.'
    village_obj.village_name = name
    village_obj.district = district
    village_obj.population = _parse_int(request.POST.get('population'))
    village_obj.injured_people = _parse_int(request.POST.get('injured_people'))
    village_obj.children = _parse_int(request.POST.get('children'))
    village_obj.elderly_people = _parse_int(request.POST.get('elderly_people'))
    village_obj.road_condition = request.POST.get('road_condition', 'Good')
    village_obj.hospital_availability = request.POST.get('hospital_availability', 'Available')
    village_obj.available_resources = request.POST.get('available_resources', '').strip()
    village_obj.disaster = Disaster.objects.filter(id=_parse_int(request.POST.get('disaster'))).first()
    village_obj.latitude = _parse_coordinate(request.POST.get('latitude'), 90)
    village_obj.longitude = _parse_coordinate(request.POST.get('longitude'), 180)
    damage = request.POST.get('damage_level', '')
    if damage in DAMAGE_VALUES + [''] and damage != village_obj.damage_level:
        village_obj.damage_level = damage
        village_obj.damage_source = 'manual' if damage else ''
        village_obj.damage_confidence = None
    village_obj.save()
    return None


@admin_required
def village(request):
    context = {'disasters': Disaster.objects.order_by('-date')}
    if request.method == 'POST':
        error = _save_village(request, Village())
        if not error:
            return redirect('villages')
        context['error'] = error

    return render(request, 'village.html', context)


@admin_required
def villages(request):
    return render(request, 'villages.html', {
        'villages': Village.objects.select_related('disaster').order_by('-id'),
    })


@admin_required
def edit_village(request, village_id):
    village_obj = get_object_or_404(Village, id=village_id)
    context = {'village': village_obj, 'disasters': Disaster.objects.order_by('-date')}

    if request.method == 'POST':
        error = _save_village(request, village_obj)
        if not error:
            return redirect('villages')
        context['error'] = error

    return render(request, 'edit_village.html', context)


@admin_required
def hospital(request):
    context = {
        'villages': Village.objects.order_by('village_name'),
        'hospitals': Hospital.objects.select_related('village').order_by('hospital_name'),
    }
    if request.method == 'POST':
        name = request.POST.get('hospital_name', '').strip()
        if not name:
            context['error'] = 'Hospital name is required.'
            return render(request, 'hospital.html', context)
        Hospital.objects.create(
            hospital_name=name,
            location=request.POST.get('location', '').strip(),
            available_beds=_parse_int(request.POST.get('available_beds')),
            emergency_facilities=request.POST.get('emergency_facilities', '').strip(),
            contact_number=request.POST.get('contact_number', '').strip(),
            village=_village_or_none(request.POST.get('village')),
        )
        return redirect('hospital')

    return render(request, 'hospital.html', context)


def _save_resource(request, resource_obj):
    name = request.POST.get('resource_name', '').strip()
    if not name:
        return 'Resource name is required.'
    resource_obj.resource_name = name
    resource_obj.quantity = _parse_int(request.POST.get('quantity'))
    resource_obj.village = _village_or_none(request.POST.get('village'))
    resource_obj.location = request.POST.get('location', '').strip() or (
        resource_obj.village.village_name if resource_obj.village else ''
    )
    resource_obj.availability = request.POST.get('availability', 'Available')
    resource_obj.save()
    return None


@admin_required
def resource(request):
    context = {'villages': Village.objects.order_by('village_name')}
    if request.method == 'POST':
        error = _save_resource(request, Resource())
        if not error:
            return redirect('resources')
        context['error'] = error

    return render(request, 'resource.html', context)


@admin_required
def resources(request):
    return render(request, 'resources.html', {
        'resources': Resource.objects.select_related('village').order_by('-id'),
    })


@admin_required
def edit_resource(request, resource_id):
    resource_obj = get_object_or_404(Resource, id=resource_id)
    context = {'resource': resource_obj, 'villages': Village.objects.order_by('village_name')}

    if request.method == 'POST':
        error = _save_resource(request, resource_obj)
        if not error:
            return redirect('resources')
        context['error'] = error

    return render(request, 'edit_resource.html', context)


@admin_required
def delete_resource(request, resource_id):
    if request.method == 'POST':
        Resource.objects.filter(id=resource_id).delete()
    return redirect('resources')


def _predicted_level(village):
    village = Village.objects.select_related('disaster').get(id=village.id)
    return village_priorities([village], _roads())[0]['level']


def _assign_form_context(data):
    return {
        'villages': Village.objects.order_by('village_name'),
        'disasters': Disaster.objects.order_by('-date'),
        'rescuers': _rescuers(),
        'resources': Resource.objects.filter(availability='Available', quantity__gt=0)
                                     .select_related('village').order_by('resource_name'),
        'form': data,
    }


@admin_required
def assign_task(request):
    if request.method != 'POST':
        form = {key: request.GET.get(key, '') for key in ('village', 'disaster')}
        target = _village_or_none(form['village'])
        if target:
            form['priority'] = _predicted_level(target)
            form['disaster'] = form['disaster'] or str(target.disaster_id or '')
        return render(request, 'assign_task.html', _assign_form_context(form))

    form = request.POST
    context = _assign_form_context(form)
    target = _village_or_none(form.get('village'))
    rescuer = _rescuers().filter(id=_parse_int(form.get('assigned_to'))).first()
    description = form.get('task_description', '').strip()
    resource_obj = Resource.objects.filter(id=_parse_int(form.get('resource'))).first()
    quantity = _parse_int(form.get('resource_quantity'))

    error = None
    if not target:
        error = 'Select the village that needs help.'
    elif not rescuer:
        error = 'Select a rescuer to assign the task to.'
    elif not description:
        error = 'Describe the task.'
    elif resource_obj and not quantity:
        error = 'Enter how many units of the resource to send.'
    if error:
        context['error'] = error
        return render(request, 'assign_task.html', context)

    start = _village_or_none(form.get('start_village')) or (resource_obj.village if resource_obj else None)

    with transaction.atomic():
        if resource_obj:
            taken = Resource.objects.filter(
                id=resource_obj.id, availability='Available', quantity__gte=quantity,
            ).update(quantity=F('quantity') - quantity)
            if not taken:
                context['error'] = f'Only {resource_obj.quantity} {resource_obj.resource_name} available.'
                return render(request, 'assign_task.html', context)
            Resource.objects.filter(id=resource_obj.id, quantity=0).update(availability='Out of Stock')

        RescueTask.objects.create(
            disaster=Disaster.objects.filter(id=_parse_int(form.get('disaster'))).first(),
            village=target,
            start_village=start,
            assigned_to=rescuer,
            resource=resource_obj,
            resource_quantity=quantity if resource_obj else 0,
            task_description=description,
            priority=form.get('priority', '').strip() or _predicted_level(target),
        )
    return redirect('tasks')


def _with_routes(tasks):
    roads = _roads()
    villages = _villages()
    coords = coordinates(villages)
    hospital_villages = {
        h.village_id: h for h in Hospital.objects.exclude(village=None).select_related('village')
    }
    for task in tasks:
        start = task.start_village_id or (task.resource.village_id if task.resource else None)
        task.route = shortest_route(roads, start, task.village_id, coords) if start else None
        task.map_id = f'task-map-{task.id}'
        task.map_data = _map_data(villages, roads, route=task.route)
        task.route_start = task.start_village or (task.resource.village if task.resource else None)
        found = nearest(roads, task.village_id, hospital_villages)
        task.hospital = hospital_villages[found[0]] if found else None
        task.hospital_km = found[1]['distance_km'] if found else None
    return tasks


def _task_queryset():
    return RescueTask.objects.select_related(
        'village', 'start_village', 'disaster', 'assigned_to', 'resource', 'resource__village',
    )


@admin_required
def tasks(request):
    status = request.GET.get('status', '')
    task_list = _task_queryset().order_by('-created_at')
    if status in STATUS_VALUES:
        task_list = task_list.filter(status=status)
    return render(request, 'tasks.html', {
        'tasks': _with_routes(list(task_list)),
        'status': status,
        'statuses': STATUS_VALUES,
    })


@rescuer_required
def rescue_dashboard(request):
    return render(request, 'rescue_dashboard.html', {
        'show_tasks': True,
        **_task_counts(RescueTask.objects.filter(assigned_to=request.user)),
        **_ai_insights(),
    })


@rescuer_required
def rescue_disasters(request):
    return render(request, 'rescue_disasters.html', {
        'disasters': Disaster.objects.all().order_by('-id'),
    })


@rescuer_required
def rescue_villages(request):
    return render(request, 'rescue_villages.html', {
        'villages': Village.objects.select_related('disaster').order_by('-id'),
    })


@rescuer_required
def rescue_tasks(request):
    my_tasks = _task_queryset()
    if not request.user.is_superuser:
        my_tasks = my_tasks.filter(assigned_to=request.user)

    if request.method == 'POST':
        task_id = _parse_int(request.POST.get('task_id'))
        new_status = request.POST.get('task_status')
        if task_id and new_status in STATUS_VALUES:
            my_tasks.filter(id=task_id).update(
                status=new_status,
                report=request.POST.get('report', '').strip(),
            )
        return redirect('rescue_tasks')

    return render(request, 'rescue_tasks.html', {
        'tasks': _with_routes(list(my_tasks.exclude(status='Completed').order_by('-created_at'))),
        'completed': my_tasks.filter(status='Completed').order_by('-updated_at')[:10],
        'statuses': STATUS_VALUES,
    })


@lru_cache(maxsize=1)
def load_damage_model():
    import tensorflow as tf
    return tf.keras.models.load_model(MODEL_PATH)


AUTO_APPLY_CONFIDENCE = 50


def _apply_damage(target, result, confidence):
    kind, _, raw_id = target.partition(':')
    obj_id = _parse_int(raw_id)
    if kind == 'village':
        village = Village.objects.filter(id=obj_id).first()
        if village:
            village.damage_level = result
            village.damage_confidence = confidence
            village.damage_source = 'model'
            village.save(update_fields=['damage_level', 'damage_confidence', 'damage_source'])
            return f'{village} damage set to {village.get_damage_level_display()}. Its priority is recalculated.'
    elif kind == 'road':
        road = Road.objects.filter(id=obj_id).select_related('from_village', 'to_village').first()
        if road:
            road.condition = DAMAGE_TO_ROAD[result]
            road.condition_confidence = confidence
            road.condition_source = 'model'
            road.save(update_fields=['condition', 'condition_confidence', 'condition_source'])
            return f'Road {road} is now {road.condition}. Routes are recalculated.'
    elif kind == 'disaster':
        disaster = Disaster.objects.filter(id=obj_id).first()
        if disaster:
            disaster.predicted_damage = result
            disaster.damage_confidence = confidence
            disaster.save(update_fields=['predicted_damage', 'damage_confidence'])
            return f'Assessment saved to {disaster}.'
    return None


@login_required(login_url='login')
def damage_prediction(request):
    context = {
        'disasters': Disaster.objects.order_by('-date', '-id'),
        'villages': Village.objects.order_by('village_name'),
        'roads': Road.objects.select_related('from_village', 'to_village').order_by('from_village__village_name'),
        'threshold': AUTO_APPLY_CONFIDENCE,
    }
    target = request.POST.get('target', '') if request.method == 'POST' else request.GET.get('target', '')
    kind, _, raw_id = target.partition(':')
    context.update({'target': target, 'target_kind': kind, 'target_id': _parse_int(raw_id)})
    if request.method != 'POST':
        return render(request, 'damage_prediction.html', context)

    if request.POST.get('confirm_result'):
        result = request.POST['confirm_result']
        confidence = _parse_coordinate(request.POST.get('confidence'), 100)
        if result in DAMAGE_VALUES:
            context['applied'] = _apply_damage(target, result, confidence)
        return render(request, 'damage_prediction.html', context)

    uploaded_file = request.FILES.get('image')
    if not uploaded_file:
        context['error'] = 'Please upload an image.'
        return render(request, 'damage_prediction.html', context)

    try:
        image = Image.open(uploaded_file).convert('RGB').resize((224, 224))
        image_array = np.expand_dims(np.array(image, dtype=np.float32), axis=0)
        model = load_damage_model()
        predictions = model.predict(image_array, verbose=0)[0]
    except ImportError:
        context['error'] = 'TensorFlow is not installed. Enter the damage level manually on the village or road instead.'
        return render(request, 'damage_prediction.html', context)
    except Exception:
        context['error'] = 'Unable to process this image. Please upload a valid image and try again.'
        return render(request, 'damage_prediction.html', context)

    predicted_index = int(np.argmax(predictions))
    result = DAMAGE_CLASSES[predicted_index]
    confidence = round(float(predictions[predicted_index]) * 100, 2)
    context.update({
        'result': result,
        'confidence': confidence,
        'probabilities': {
            DAMAGE_CLASSES[i]: round(float(predictions[i]) * 100, 2) for i in range(len(DAMAGE_CLASSES))
        },
    })
    if target and confidence >= AUTO_APPLY_CONFIDENCE:
        context['applied'] = _apply_damage(target, result, confidence)
    elif target:
        context['needs_review'] = True

    return render(request, 'damage_prediction.html', context)


@login_required(login_url='login')
def road_accessibility(request):
    context = {}
    if request.method == 'POST' and _is_admin(request.user):
        road_id = _parse_int(request.POST.get('road_id'))
        condition = request.POST.get('condition')
        if road_id:
            if request.POST.get('delete'):
                Road.objects.filter(id=road_id).delete()
            elif condition in ROAD_VALUES:
                Road.objects.filter(id=road_id).update(
                    condition=condition, condition_source='manual', condition_confidence=None,
                )
            return redirect('road_accessibility')

        start = _village_or_none(request.POST.get('from_village'))
        end = _village_or_none(request.POST.get('to_village'))
        distance = _parse_float(request.POST.get('distance_km'))
        if not (start and end and distance) or start == end or condition not in ROAD_VALUES:
            context['error'] = 'Pick two different villages, a distance above 0 and a condition.'
        elif Road.objects.filter(
            Q(from_village=start, to_village=end) | Q(from_village=end, to_village=start)
        ).exists():
            context['error'] = f'A road between {start} and {end} already exists.'
        else:
            Road.objects.create(from_village=start, to_village=end, distance_km=distance, condition=condition)
            return redirect('road_accessibility')

    roads = _roads()
    roads.sort(key=lambda r: (r.from_village.village_name, r.to_village.village_name))
    counts = road_counts(roads)
    context.update({
        'roads': roads,
        'total_roads': len(roads),
        'open_count': counts['Open'],
        'restricted_count': counts['Restricted'],
        'blocked_count': counts['Blocked'],
        'villages': Village.objects.order_by('village_name'),
        'conditions': ROAD_VALUES,
        'can_edit': _is_admin(request.user),
        'map_data': _map_data(_villages(), roads),
    })
    return render(request, 'road_accessibility.html', context)


@login_required(login_url='login')
def village_priority(request):
    rows = village_priorities(_villages(), _roads())
    model = load_priority_model()
    drivers = sorted(
        zip(model['features'], (w[2] - w[0] for w in model['weights'])),
        key=lambda pair: pair[1], reverse=True,
    )
    return render(request, 'village_priority.html', {
        'villages': rows,
        'total_villages': len(rows),
        'high_count': sum(1 for row in rows if row['level'] == 'High'),
        'model': model,
        'drivers': [(name.replace('_', ' '), round(weight, 2)) for name, weight in drivers],
        'confusion': zip(model['levels'], model['confusion_matrix']),
    })


@login_required(login_url='login')
def route_optimization(request):
    roads = _roads()
    villages = _villages()
    plan, depots = dispatch_plan(villages, Resource.objects.select_related('village'), roads)
    context = {
        'routes': plan,
        'total_routes': len(plan),
        'depots': depots,
        'villages': sorted(villages, key=lambda v: v.village_name),
        'total_roads': len(roads),
    }

    start = _village_or_none(request.GET.get('from'))
    end = _village_or_none(request.GET.get('to'))
    route = None
    if start and end:
        route = shortest_route(roads, start.id, end.id, coordinates(villages))
        context.update({'start': start, 'end': end, 'route': route, 'searched': True})
    context['map_data'] = _map_data(villages, roads, plan, route)
    return render(request, 'route_optimization.html', context)
