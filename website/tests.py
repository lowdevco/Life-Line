import json
import tempfile
from io import BytesIO, StringIO
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from django.contrib.auth.models import Group, User
from django.core.files.uploadedfile import SimpleUploadedFile
from django.core.management import call_command
from django.test import TestCase
from django.urls import reverse

from .analytics import (
    build_graph, coordinates, dijkstra, haversine_km, nearest, roads_by_village, shortest_route,
    village_access, village_priorities,
)
from .models import Disaster, Hospital, RescueTask, Resource, Road, Village
from .priority_model import predict_proba


def make_user(username, group=None):
    user = User.objects.create_user(username=username, password='secret')
    if group:
        user.groups.add(Group.objects.get_or_create(name=group)[0])
    return user


class RoleAccessTests(TestCase):
    def setUp(self):
        make_user('admin1', 'admin')
        make_user('rescue1', 'rescue')

    def test_admin_can_access_dashboard(self):
        self.client.login(username='admin1', password='secret')
        self.assertEqual(self.client.get(reverse('dashboard')).status_code, 200)

    def test_rescuer_redirected_from_admin_dashboard(self):
        self.client.login(username='rescue1', password='secret')
        self.assertRedirects(self.client.get(reverse('dashboard')), reverse('rescue_dashboard'))

    def test_rescuer_can_access_rescue_dashboard(self):
        self.client.login(username='rescue1', password='secret')
        self.assertEqual(self.client.get(reverse('rescue_dashboard')).status_code, 200)

    def test_user_without_role_is_not_stuck_in_redirect_loop(self):
        make_user('nobody')
        response = self.client.post(reverse('login'), {'username': 'nobody', 'password': 'secret'})
        self.assertEqual(response.status_code, 200)
        self.assertIn('no role', response.context['error'])
        self.client.force_login(User.objects.get(username='nobody'))
        response = self.client.get(reverse('dashboard'))
        self.assertEqual(response.status_code, 200)
        self.assertIn('no role', response.context['error'])

    def test_signup_cannot_grant_admin_role(self):
        self.client.post(reverse('register'), {
            'fullname': 'Eve',
            'username': 'eve',
            'password': 'Str0ng-pass!',
            'confirm_password': 'Str0ng-pass!',
            'role': 'admin',
        })
        eve = User.objects.get(username='eve')
        self.assertEqual(list(eve.groups.values_list('name', flat=True)), ['rescue'])

    def test_login_form_posts_to_slash_url(self):
        self.assertContains(self.client.get(reverse('login')), 'action="/login/"')


class CrudTests(TestCase):
    def setUp(self):
        make_user('admin2', 'admin')
        self.client.login(username='admin2', password='secret')

    def village_data(self, **extra):
        data = {
            'village_name': 'Kalloor', 'district': 'Nilgiris', 'population': 500,
            'injured_people': 12, 'children': 80, 'elderly_people': 45,
            'road_condition': 'Damaged', 'hospital_availability': 'Available',
            'available_resources': 'Water',
        }
        data.update(extra)
        return data

    def test_village_create_and_edit(self):
        disaster = Disaster.objects.create(disaster_type='Flood', date='2026-12-14', location='Coonoor')
        self.assertRedirects(self.client.post(reverse('village'), self.village_data(disaster=disaster.id)),
                             reverse('villages'))
        village = Village.objects.get(village_name='Kalloor')
        self.assertEqual(village.disaster, disaster)

        self.client.post(reverse('edit_village', args=[village.id]),
                         self.village_data(village_name='Kalloor North', road_condition='Good'))
        village.refresh_from_db()
        self.assertEqual(village.village_name, 'Kalloor North')
        self.assertIsNone(village.disaster)

    def test_village_requires_name(self):
        response = self.client.post(reverse('village'), self.village_data(village_name=' '))
        self.assertIn('error', response.context)
        self.assertFalse(Village.objects.exists())

    def test_resource_create_edit_delete(self):
        depot = Village.objects.create(village_name='Ooty', district='Nilgiris')
        self.client.post(reverse('resource'), {
            'resource_name': 'Blankets', 'quantity': 100, 'location': '', 'village': depot.id,
            'availability': 'Available',
        })
        resource = Resource.objects.get(resource_name='Blankets')
        self.assertEqual(resource.village, depot)
        self.assertEqual(resource.location, 'Ooty')

        self.client.post(reverse('edit_resource', args=[resource.id]), {
            'resource_name': 'Blankets', 'quantity': 50, 'location': 'Depot B',
            'availability': 'Distributed',
        })
        resource.refresh_from_db()
        self.assertEqual(resource.quantity, 50)
        self.assertIsNone(resource.village)

        self.client.post(reverse('delete_resource', args=[resource.id]))
        self.assertFalse(Resource.objects.filter(id=resource.id).exists())

    def test_disaster_rejects_missing_date(self):
        response = self.client.post(reverse('disaster'), {
            'disaster_type': 'Flood', 'date': '', 'location': 'Coonoor',
        })
        self.assertIn('error', response.context)
        self.assertEqual(Disaster.objects.count(), 0)

    def test_disaster_and_hospital_create(self):
        self.assertRedirects(self.client.post(reverse('disaster'), {
            'disaster_type': 'Flood', 'date': '2026-12-14', 'location': 'Coonoor', 'severity': 'High',
        }), reverse('disasters'))
        self.assertContains(self.client.get(reverse('disasters')), 'Coonoor')

        ooty = Village.objects.create(village_name='Ooty', district='Nilgiris')
        self.client.post(reverse('hospital'), {
            'hospital_name': 'District Hospital', 'location': 'Ooty', 'village': ooty.id,
            'available_beds': 25,
        })
        self.assertEqual(Hospital.objects.get().village, ooty)

    def test_admin_manages_roads(self):
        a = Village.objects.create(village_name='A', district='X')
        b = Village.objects.create(village_name='B', district='X')
        url = reverse('road_accessibility')
        self.client.post(url, {'from_village': a.id, 'to_village': b.id, 'distance_km': 5, 'condition': 'Open'})
        road = Road.objects.get()
        response = self.client.post(url, {'from_village': b.id, 'to_village': a.id, 'distance_km': 5,
                                          'condition': 'Open'})
        self.assertIn('already exists', response.context['error'])
        self.client.post(url, {'road_id': road.id, 'condition': 'Blocked'})
        road.refresh_from_db()
        self.assertEqual(road.condition, 'Blocked')

    def test_rescuer_cannot_edit_roads(self):
        a = Village.objects.create(village_name='A', district='X')
        b = Village.objects.create(village_name='B', district='X')
        make_user('rescue9', 'rescue')
        self.client.login(username='rescue9', password='secret')
        self.client.post(reverse('road_accessibility'),
                         {'from_village': a.id, 'to_village': b.id, 'distance_km': 5, 'condition': 'Open'})
        self.assertFalse(Road.objects.exists())


class TaskWorkflowTests(TestCase):
    def setUp(self):
        self.admin = make_user('coordinator', 'admin')
        self.rescuer = make_user('ravi', 'rescue')
        self.other = make_user('meena', 'rescue')
        self.ooty = Village.objects.create(village_name='Ooty', district='Nilgiris', population=1000)
        self.ketti = Village.objects.create(village_name='Ketti', district='Nilgiris', population=100)
        self.coonoor = Village.objects.create(village_name='Coonoor', district='Nilgiris', population=500,
                                              injured_people=80, road_condition='Damaged')
        Road.objects.create(from_village=self.ooty, to_village=self.ketti, distance_km=8)
        Road.objects.create(from_village=self.ketti, to_village=self.coonoor, distance_km=12)
        Road.objects.create(from_village=self.ooty, to_village=self.coonoor, distance_km=30)
        Hospital.objects.create(hospital_name='HQ Hospital', location='Ooty', village=self.ooty)
        self.water = Resource.objects.create(resource_name='Water', quantity=100, location='Ooty depot',
                                             village=self.ooty)
        self.disaster = Disaster.objects.create(disaster_type='Landslide', date='2026-12-14', location='Coonoor')

    def assign(self, **extra):
        data = {
            'village': self.coonoor.id, 'disaster': self.disaster.id, 'assigned_to': self.rescuer.id,
            'task_description': 'Deliver water', 'resource': self.water.id, 'resource_quantity': 40,
        }
        data.update(extra)
        self.client.login(username='coordinator', password='secret')
        return self.client.post(reverse('assign_task'), data)

    def test_assign_task_allocates_stock_and_sets_route(self):
        self.assertRedirects(self.assign(), reverse('tasks'))
        task = RescueTask.objects.get()
        self.assertEqual(task.assigned_to, self.rescuer)
        self.assertEqual(task.start_village, self.ooty)
        self.assertIn(task.priority, ['Low', 'Medium', 'High'])
        self.water.refresh_from_db()
        self.assertEqual(self.water.quantity, 60)

        response = self.client.get(reverse('tasks'))
        route = response.context['tasks'][0].route
        self.assertEqual(route['distance_km'], 20)
        self.assertEqual([leg['to'].village_name for leg in route['legs']], ['Ketti', 'Coonoor'])

    def test_assign_rejects_more_stock_than_available(self):
        response = self.assign(resource_quantity=500)
        self.assertIn('Only 100', response.context['error'])
        self.assertFalse(RescueTask.objects.exists())
        self.water.refresh_from_db()
        self.assertEqual(self.water.quantity, 100)

    def test_using_all_stock_marks_resource_out(self):
        self.assign(resource_quantity=100)
        self.water.refresh_from_db()
        self.assertEqual(self.water.availability, 'Out of Stock')

    def test_assign_requires_village_and_rescuer(self):
        self.assertIn('error', self.assign(village='').context)
        self.assertIn('error', self.assign(assigned_to=self.admin.id).context)
        self.assertFalse(RescueTask.objects.exists())

    def test_rescuer_sees_and_updates_only_own_tasks(self):
        self.assign()
        task = RescueTask.objects.get()

        self.client.login(username='meena', password='secret')
        self.assertEqual(self.client.get(reverse('rescue_tasks')).context['tasks'], [])
        self.client.post(reverse('rescue_tasks'), {'task_id': task.id, 'task_status': 'Completed'})
        task.refresh_from_db()
        self.assertEqual(task.status, 'Pending')

        self.client.login(username='ravi', password='secret')
        response = self.client.get(reverse('rescue_tasks'))
        shown = response.context['tasks'][0]
        self.assertEqual(shown.hospital.hospital_name, 'HQ Hospital')
        self.assertEqual(shown.hospital_km, 20)
        self.client.post(reverse('rescue_tasks'), {
            'task_id': task.id, 'task_status': 'Completed', 'report': '40 cans delivered',
        })
        task.refresh_from_db()
        self.assertEqual((task.status, task.report), ('Completed', '40 cans delivered'))

        self.client.login(username='coordinator', password='secret')
        self.assertContains(self.client.get(reverse('tasks') + '?status=Completed'), '40 cans delivered')


class AiPageTests(TestCase):
    def test_ai_pages_render_for_both_roles(self):
        call_command('seed_demo', stdout=StringIO())
        make_user('admin3', 'admin')
        make_user('rescue3', 'rescue')
        for user in ('admin3', 'rescue3'):
            self.client.login(username=user, password='secret')
            for url_name in ('road_accessibility', 'village_priority', 'route_optimization'):
                self.assertContains(self.client.get(reverse(url_name)), 'Coonoor')

        response = self.client.get(reverse('route_optimization'), {
            'from': Village.objects.get(village_name='Ooty').id,
            'to': Village.objects.get(village_name='Manjoor').id,
        })
        route = response.context['route']
        self.assertEqual([leg['to'].village_name for leg in route['legs']], ['Kundah', 'Manjoor'])
        self.assertEqual(route['distance_km'], 43)

    def test_seed_is_idempotent(self):
        call_command('seed_demo', stdout=StringIO())
        call_command('seed_demo', stdout=StringIO())
        self.assertEqual(Village.objects.count(), 11)
        self.assertEqual(Road.objects.count(), 14)


class AnalyticsTests(TestCase):
    def test_priority_model_ranks_extremes(self):
        worst = Village(id=1, population=200, injured_people=200, children=100, elderly_people=100,
                        road_condition='Blocked', hospital_availability='Not Available',
                        damage_level='destroyed')
        best = Village(id=2, population=1000, injured_people=0, road_condition='Good',
                       damage_level='no_damage')
        rows = village_priorities([best, worst])
        self.assertEqual([r['village'] for r in rows], [worst, best])
        self.assertEqual([r['level'] for r in rows], ['High', 'Low'])

    def test_image_damage_raises_priority(self):
        def score(damage):
            village = Village(id=1, population=1000, injured_people=40, children=200, elderly_people=150,
                              road_condition='Damaged', damage_level=damage)
            return village_priorities([village])[0]['score']
        self.assertGreater(score('destroyed'), score('minor_damage'))
        self.assertGreater(score('minor_damage'), score('no_damage'))

    def test_access_comes_from_connected_roads(self):
        a, b, c = (Village(id=i, village_name=n, road_condition='Good') for i, n in enumerate('ABC', start=1))
        roads = [Road(from_village=a, to_village=b, distance_km=3, condition='Blocked'),
                 Road(from_village=b, to_village=c, distance_km=3, condition='Restricted')]
        connected = roads_by_village(roads)
        self.assertEqual(village_access(a, connected), 'Blocked')
        self.assertEqual(village_access(b, connected), 'Restricted')
        self.assertEqual(village_access(Village(id=9, road_condition='Damaged'), connected), 'Restricted')

    def test_dijkstra_prefers_cheapest_and_skips_blocked(self):
        a, b, c, d = (Village(id=i, village_name=n) for i, n in enumerate('ABCD', start=1))
        roads = [
            Road(from_village=a, to_village=b, distance_km=4),
            Road(from_village=b, to_village=c, distance_km=4),
            Road(from_village=a, to_village=c, distance_km=10),
            Road(from_village=c, to_village=d, distance_km=1, condition='Blocked'),
        ]
        route = shortest_route(roads, 1, 3)
        self.assertEqual(route['distance_km'], 8)
        self.assertEqual([leg['to'] for leg in route['legs']], [b, c])
        self.assertEqual(shortest_route(roads, 3, 1)['distance_km'], 8)
        self.assertIsNone(shortest_route(roads, 1, 4))
        self.assertEqual(shortest_route(roads, 2, 2)['legs'], [])

    def test_restricted_roads_cost_more(self):
        a, b, c = (Village(id=i, village_name=n) for i, n in enumerate('ABC', start=1))
        roads = [
            Road(from_village=a, to_village=c, distance_km=10, condition='Restricted'),
            Road(from_village=a, to_village=b, distance_km=6),
            Road(from_village=b, to_village=c, distance_km=6),
        ]
        self.assertEqual(shortest_route(roads, 1, 3)['distance_km'], 12)
        self.assertEqual(nearest(roads, 3, [1, 2])[0], 2)


class PageSmokeTests(TestCase):
    def test_every_page_renders_with_shared_sidebar(self):
        call_command('seed_demo', stdout=StringIO())
        make_user('admin4', 'admin')
        make_user('rescue4', 'rescue')
        village = Village.objects.first()
        resource = Resource.objects.first()
        admin_pages = [
            'dashboard', 'disaster', 'disasters', 'village', 'villages', 'hospital', 'resource',
            'resources', 'assign_task', 'tasks',
        ]
        shared_pages = ['damage_prediction', 'road_accessibility', 'village_priority', 'route_optimization']
        rescuer_pages = ['rescue_dashboard', 'rescue_tasks', 'rescue_disasters', 'rescue_villages']

        self.client.login(username='admin4', password='secret')
        urls = [reverse(name) for name in admin_pages + shared_pages]
        urls += [reverse('edit_village', args=[village.id]), reverse('edit_resource', args=[resource.id])]
        for url in urls:
            response = self.client.get(url)
            self.assertEqual(response.status_code, 200, url)
            self.assertContains(response, 'EMERGENCY RESPONSE', count=1)

        self.client.login(username='rescue4', password='secret')
        for name in rescuer_pages + shared_pages:
            response = self.client.get(reverse(name))
            self.assertEqual(response.status_code, 200, name)
            self.assertContains(response, 'RESCUE OPERATIONS', count=1)


class AStarTests(TestCase):
    def test_a_star_matches_dijkstra_on_seed_network_and_explores_less(self):
        call_command('seed_demo', stdout=StringIO())
        villages = list(Village.objects.all())
        roads = list(Road.objects.select_related('from_village', 'to_village'))
        coords = coordinates(villages)
        graph = build_graph(roads)
        saved = 0
        for start in villages:
            dist, _ = dijkstra(graph, start.id)
            for end in villages:
                route = shortest_route(roads, start.id, end.id, coords)
                if end.id not in dist:
                    self.assertIsNone(route)
                    continue
                self.assertAlmostEqual(route['cost'], round(dist[end.id], 1))
                self.assertLessEqual(route['explored'], route['dijkstra_explored'])
                saved += route['dijkstra_explored'] - route['explored']
        self.assertGreater(saved, 0)

    def test_seed_roads_are_never_shorter_than_straight_line(self):
        call_command('seed_demo', stdout=StringIO())
        for road in Road.objects.select_related('from_village', 'to_village'):
            a, b = road.from_village, road.to_village
            straight = haversine_km((a.latitude, a.longitude), (b.latitude, b.longitude))
            self.assertGreaterEqual(road.distance_km, straight, road)


class FakeDamageModel:
    def __init__(self, probabilities):
        self.probabilities = np.array([probabilities])

    def predict(self, *args, **kwargs):
        return self.probabilities


def photo():
    data = BytesIO()
    Image.new('RGB', (40, 40), (90, 80, 70)).save(data, 'PNG')
    return SimpleUploadedFile('field.png', data.getvalue(), content_type='image/png')


class DamageWorkflowTests(TestCase):
    def setUp(self):
        make_user('field', 'rescue')
        self.client.login(username='field', password='secret')
        self.a = Village.objects.create(village_name='A', district='X', population=100)
        self.b = Village.objects.create(village_name='B', district='X', population=100)
        self.road = Road.objects.create(from_village=self.a, to_village=self.b, distance_km=5)

    def assess(self, target, probabilities):
        model = FakeDamageModel(probabilities)
        with mock.patch('website.views.load_damage_model', return_value=model):
            return self.client.post(reverse('damage_prediction'), {'image': photo(), 'target': target})

    def test_confident_road_photo_blocks_road_and_routing_avoids_it(self):
        response = self.assess(f'road:{self.road.id}', [0.9, 0.05, 0.03, 0.02])
        self.assertIn('Blocked', response.context['applied'])
        self.road.refresh_from_db()
        self.assertEqual((self.road.condition, self.road.condition_source), ('Blocked', 'model'))
        self.assertIsNone(shortest_route([self.road], self.a.id, self.b.id))

    def test_confident_village_photo_sets_damage(self):
        self.assess(f'village:{self.a.id}', [0.05, 0.85, 0.05, 0.05])
        self.a.refresh_from_db()
        self.assertEqual((self.a.damage_level, self.a.damage_source), ('major_damage', 'model'))
        self.assertEqual(self.a.damage_confidence, 85.0)

    def test_low_confidence_needs_human_confirmation(self):
        response = self.assess(f'village:{self.a.id}', [0.4, 0.3, 0.2, 0.1])
        self.assertTrue(response.context['needs_review'])
        self.a.refresh_from_db()
        self.assertEqual(self.a.damage_level, '')

        self.client.post(reverse('damage_prediction'), {
            'target': f'village:{self.a.id}', 'confirm_result': 'destroyed', 'confidence': '40',
        })
        self.a.refresh_from_db()
        self.assertEqual(self.a.damage_level, 'destroyed')

    def test_manual_damage_entry_overrides_model(self):
        self.a.damage_level, self.a.damage_source = 'destroyed', 'model'
        self.a.save()
        make_user('boss', 'admin')
        self.client.login(username='boss', password='secret')
        self.client.post(reverse('edit_village', args=[self.a.id]), {
            'village_name': 'A', 'district': 'X', 'population': 100, 'damage_level': 'minor_damage',
            'latitude': '11.4', 'longitude': '76.7',
        })
        self.a.refresh_from_db()
        self.assertEqual((self.a.damage_level, self.a.damage_source), ('minor_damage', 'manual'))
        self.assertEqual((self.a.latitude, self.a.longitude), (11.4, 76.7))


class PriorityTrainingTests(TestCase):
    def test_training_command_writes_a_usable_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'model.json'
            with mock.patch('website.management.commands.train_priority_model.MODEL_PATH', path):
                call_command('train_priority_model', samples=1500, stdout=StringIO())
            model = json.loads(path.read_text())
        self.assertGreater(model['test_accuracy'], 0.85)
        self.assertEqual(len(predict_proba(model, [[0.1] * 7])[0]), 3)
