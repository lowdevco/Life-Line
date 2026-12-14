from django.contrib.auth.models import Group, User
from django.test import TestCase
from django.urls import reverse

from .models import Disaster, Hospital, RescueTask, Resource, Village


class RoleAccessTests(TestCase):
    def setUp(self):
        admin_group, _ = Group.objects.get_or_create(name='admin')
        rescue_group, _ = Group.objects.get_or_create(name='rescue')

        self.admin_user = User.objects.create_user(username='admin1', password='secret')
        self.admin_user.groups.add(admin_group)

        self.rescue_user = User.objects.create_user(username='rescue1', password='secret')
        self.rescue_user.groups.add(rescue_group)

    def test_admin_can_access_dashboard_but_not_redirected(self):
        self.client.login(username='admin1', password='secret')
        response = self.client.get(reverse('dashboard'))
        self.assertEqual(response.status_code, 200)

    def test_rescuer_redirected_from_admin_dashboard(self):
        self.client.login(username='rescue1', password='secret')
        response = self.client.get(reverse('dashboard'))
        self.assertRedirects(response, reverse('rescue_dashboard'))

    def test_rescuer_can_access_rescue_dashboard(self):
        self.client.login(username='rescue1', password='secret')
        response = self.client.get(reverse('rescue_dashboard'))
        self.assertEqual(response.status_code, 200)


class CrudWorkflowTests(TestCase):
    def setUp(self):
        admin_group, _ = Group.objects.get_or_create(name='admin')
        rescue_group, _ = Group.objects.get_or_create(name='rescue')

        self.admin_user = User.objects.create_user(username='admin2', password='secret')
        self.admin_user.groups.add(admin_group)

        self.rescue_user = User.objects.create_user(username='rescue2', password='secret')
        self.rescue_user.groups.add(rescue_group)

    def test_village_create_and_edit(self):
        self.client.login(username='admin2', password='secret')
        res = self.client.post(reverse('village'), {
            'village_name': 'Kalloor',
            'district': 'Nilgiris',
            'population': 500,
            'injured_people': 12,
            'children': 80,
            'elderly_people': 45,
            'road_condition': 'Damaged',
            'hospital_availability': 'Available',
            'available_resources': 'Water',
        })
        self.assertRedirects(res, reverse('villages'))
        village = Village.objects.get(village_name='Kalloor')

        edit_res = self.client.post(reverse('edit_village', args=[village.id]), {
            'village_name': 'Kalloor North',
            'district': 'Nilgiris',
            'population': 520,
            'injured_people': 10,
            'children': 80,
            'elderly_people': 45,
            'road_condition': 'Good',
            'hospital_availability': 'Available',
            'available_resources': 'Water, Food',
        })
        self.assertRedirects(edit_res, reverse('villages'))
        village.refresh_from_db()
        self.assertEqual(village.village_name, 'Kalloor North')

    def test_resource_create_edit_delete(self):
        self.client.login(username='admin2', password='secret')
        res = self.client.post(reverse('resource'), {
            'resource_name': 'Blankets',
            'quantity': 100,
            'location': 'Depot A',
            'availability': 'Available',
        })
        self.assertRedirects(res, reverse('resources'))
        resource = Resource.objects.get(resource_name='Blankets')

        self.client.post(reverse('edit_resource', args=[resource.id]), {
            'resource_name': 'Blankets',
            'quantity': 50,
            'location': 'Depot B',
            'availability': 'Distributed',
        })
        resource.refresh_from_db()
        self.assertEqual(resource.quantity, 50)

        self.client.post(reverse('delete_resource', args=[resource.id]))
        self.assertFalse(Resource.objects.filter(id=resource.id).exists())

    def test_disaster_hospital_and_task_flow(self):
        self.client.login(username='admin2', password='secret')
        self.client.post(reverse('disaster'), {
            'disaster_type': 'Flood',
            'date': '2026-12-14',
            'location': 'Coonoor',
            'severity': 'High',
            'description': 'Heavy rainfall flooding',
        })
        self.assertEqual(Disaster.objects.count(), 1)

        self.client.post(reverse('hospital'), {
            'hospital_name': 'District Hospital',
            'location': 'Ooty',
            'available_beds': 25,
            'emergency_facilities': 'ICU, Ambulance',
            'contact_number': '0423-2442211',
        })
        self.assertEqual(Hospital.objects.count(), 1)

        self.client.post(reverse('assign_task'), {
            'village_name': 'Kalloor',
            'task_description': 'Evacuate injured residents',
            'priority': 'High',
            'assigned_team': 'rescue',
        })
        task = RescueTask.objects.get(village_name='Kalloor')

        self.client.login(username='rescue2', password='secret')
        self.client.post(reverse('rescue_tasks'), {
            'task_id': task.id,
            'task_status': 'Completed',
        })
        task.refresh_from_db()
        self.assertEqual(task.status, 'Completed')

    def test_csv_views_handle_missing_files_gracefully(self):
        self.client.login(username='admin2', password='secret')
        for url_name in ('road_accessibility', 'village_priority', 'route_optimization'):
            response = self.client.get(reverse(url_name))
            self.assertEqual(response.status_code, 200)
            self.assertIn('error', response.context)
