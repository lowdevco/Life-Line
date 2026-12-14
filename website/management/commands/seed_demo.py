import datetime

from django.core.management.base import BaseCommand
from django.db import transaction

from website.models import Disaster, Hospital, Resource, Road, Village

# shortcut: coordinates are approximate town centres, replace with surveyed points for real use
VILLAGES = [
    # name, population, injured, children, elderly, road, hospital, affected, damage, lat, lng
    ('Ooty', 8800, 12, 1500, 1200, 'Good', 'Available', False, 'no_damage', 11.4102, 76.6950),
    ('Lovedale', 2100, 4, 380, 300, 'Good', 'Not Available', False, '', 11.3820, 76.7130),
    ('Ketti', 3400, 45, 610, 520, 'Damaged', 'Not Available', True, 'major_damage', 11.3770, 76.7400),
    ('Coonoor', 6200, 96, 1100, 950, 'Damaged', 'Available', True, 'minor_damage', 11.3530, 76.7959),
    ('Aravenu', 1900, 58, 340, 310, 'Damaged', 'Not Available', True, '', 11.3880, 76.8380),
    ('Kotagiri', 4300, 9, 760, 640, 'Good', 'Available', False, 'no_damage', 11.4219, 76.8613),
    ('Naduvattam', 1500, 3, 260, 220, 'Good', 'Not Available', False, '', 11.4800, 76.5470),
    ('Gudalur', 5600, 7, 990, 830, 'Good', 'Available', False, 'no_damage', 11.5030, 76.4930),
    ('Masinagudi', 1700, 2, 300, 240, 'Good', 'Not Available', False, '', 11.5690, 76.6390),
    ('Kundah', 2600, 64, 470, 410, 'Damaged', 'Not Available', True, 'major_damage', 11.2900, 76.6400),
    ('Manjoor', 1300, 82, 240, 230, 'Blocked', 'Not Available', True, 'destroyed', 11.2950, 76.5880),
]

ROADS = [
    ('Ooty', 'Lovedale', 6, 'Open'),
    ('Ooty', 'Ketti', 8, 'Open'),
    ('Lovedale', 'Coonoor', 14, 'Open'),
    ('Ketti', 'Coonoor', 12, 'Restricted'),
    ('Coonoor', 'Aravenu', 10, 'Restricted'),
    ('Aravenu', 'Kotagiri', 11, 'Open'),
    ('Ooty', 'Kotagiri', 29, 'Open'),
    ('Ooty', 'Naduvattam', 25, 'Open'),
    ('Naduvattam', 'Gudalur', 25, 'Open'),
    ('Ooty', 'Masinagudi', 30, 'Restricted'),
    ('Masinagudi', 'Gudalur', 30, 'Open'),
    ('Ooty', 'Kundah', 30, 'Open'),
    ('Kundah', 'Manjoor', 13, 'Restricted'),
    ('Ketti', 'Manjoor', 25, 'Blocked'),
]

RESOURCES = [
    ('Food Packets', 500, 'Ooty'),
    ('Drinking Water', 800, 'Ooty'),
    ('Rescue Vehicles', 6, 'Ooty'),
    ('Medicines', 200, 'Coonoor'),
    ('Blankets', 300, 'Kotagiri'),
    ('First Aid Kits', 150, 'Gudalur'),
]

HOSPITALS = [
    ('Government Headquarters Hospital', 'Ooty', 40, 'ICU, Trauma care, Blood bank'),
    ('Government Hospital Coonoor', 'Coonoor', 18, 'Emergency ward, X-ray'),
    ('Government Hospital Kotagiri', 'Kotagiri', 12, 'Emergency ward'),
    ('Government Hospital Gudalur', 'Gudalur', 20, 'Emergency ward, Ambulance'),
]


class Command(BaseCommand):
    help = 'Add demo Nilgiris villages, roads, resources, hospitals and a disaster. Existing records are kept.'

    @transaction.atomic
    def handle(self, *args, **options):
        disaster, _ = Disaster.objects.get_or_create(
            disaster_type='Landslide',
            location='Coonoor',
            defaults={
                'date': datetime.date.today(),
                'severity': 'High',
                'description': 'Heavy rain triggered landslides along the Coonoor and Kundah ghat roads.',
            },
        )

        villages = {}
        for name, pop, injured, children, elderly, road, hospital, affected, damage, lat, lng in VILLAGES:
            village, created = Village.objects.get_or_create(
                village_name=name,
                defaults={
                    'district': 'Nilgiris',
                    'population': pop,
                    'injured_people': injured,
                    'children': children,
                    'elderly_people': elderly,
                    'road_condition': road,
                    'hospital_availability': hospital,
                    'disaster': disaster if affected else None,
                    'damage_level': damage,
                    'damage_source': 'manual' if damage else '',
                    'latitude': lat,
                    'longitude': lng,
                },
            )
            if not created and village.latitude is None:
                village.latitude, village.longitude = lat, lng
                village.save(update_fields=['latitude', 'longitude'])
            villages[name] = village

        for start, end, km, condition in ROADS:
            if not Road.objects.filter(from_village=villages[end], to_village=villages[start]).exists():
                Road.objects.get_or_create(
                    from_village=villages[start], to_village=villages[end],
                    defaults={'distance_km': km, 'condition': condition},
                )

        for name, qty, place in RESOURCES:
            Resource.objects.get_or_create(
                resource_name=name, village=villages[place],
                defaults={'quantity': qty, 'location': f'{place} depot'},
            )

        for name, place, beds, facilities in HOSPITALS:
            Hospital.objects.get_or_create(
                hospital_name=name,
                defaults={
                    'location': place,
                    'village': villages[place],
                    'available_beds': beds,
                    'emergency_facilities': facilities,
                },
            )

        self.stdout.write(self.style.SUCCESS(
            f'Demo data ready: {Village.objects.count()} villages, {Road.objects.count()} roads, '
            f'{Resource.objects.count()} resources, {Hospital.objects.count()} hospitals.'
        ))
