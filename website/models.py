from django.conf import settings
from django.db import models

ROAD_CONDITIONS = [('Open', 'Open'), ('Restricted', 'Restricted'), ('Blocked', 'Blocked')]
DAMAGE_LEVELS = [
    ('no_damage', 'No damage'),
    ('minor_damage', 'Minor damage'),
    ('major_damage', 'Major damage'),
    ('destroyed', 'Destroyed'),
]
SOURCES = [('manual', 'Manual'), ('model', 'Image model')]
TASK_STATUSES = [('Pending', 'Pending'), ('In Progress', 'In Progress'), ('Completed', 'Completed')]


class Village(models.Model):
    village_name = models.CharField(max_length=100)
    district = models.CharField(max_length=100)
    population = models.PositiveIntegerField(default=0)
    injured_people = models.PositiveIntegerField(default=0)
    children = models.PositiveIntegerField(default=0)
    elderly_people = models.PositiveIntegerField(default=0)
    road_condition = models.CharField(max_length=50, default="Good")
    hospital_availability = models.CharField(max_length=50, default="Available")
    available_resources = models.TextField(blank=True)
    disaster = models.ForeignKey(
        'Disaster', null=True, blank=True, on_delete=models.SET_NULL, related_name='villages'
    )
    latitude = models.FloatField(null=True, blank=True)
    longitude = models.FloatField(null=True, blank=True)
    damage_level = models.CharField(max_length=20, choices=DAMAGE_LEVELS, blank=True)
    damage_confidence = models.FloatField(null=True, blank=True)
    damage_source = models.CharField(max_length=10, choices=SOURCES, blank=True)

    def __str__(self):
        return self.village_name


class Road(models.Model):
    from_village = models.ForeignKey(Village, on_delete=models.CASCADE, related_name='roads_out')
    to_village = models.ForeignKey(Village, on_delete=models.CASCADE, related_name='roads_in')
    distance_km = models.FloatField()
    condition = models.CharField(max_length=20, choices=ROAD_CONDITIONS, default='Open')
    condition_source = models.CharField(max_length=10, choices=SOURCES, default='manual')
    condition_confidence = models.FloatField(null=True, blank=True)

    class Meta:
        constraints = [
            models.UniqueConstraint(fields=['from_village', 'to_village'], name='unique_road'),
        ]

    def __str__(self):
        return f"{self.from_village} - {self.to_village}"


class Resource(models.Model):
    resource_name = models.CharField(max_length=100)
    quantity = models.PositiveIntegerField(default=0)
    location = models.CharField(max_length=200)
    availability = models.CharField(max_length=50, default="Available")
    village = models.ForeignKey(
        Village, null=True, blank=True, on_delete=models.SET_NULL, related_name='resources'
    )

    def __str__(self):
        return self.resource_name


class Disaster(models.Model):
    disaster_type = models.CharField(max_length=100)
    date = models.DateField()
    location = models.CharField(max_length=200)
    severity = models.CharField(max_length=50, default="Medium")
    description = models.TextField(blank=True)
    predicted_damage = models.CharField(max_length=30, blank=True)
    damage_confidence = models.FloatField(null=True, blank=True)

    def __str__(self):
        return f"{self.disaster_type} - {self.location}"


class Hospital(models.Model):
    hospital_name = models.CharField(max_length=150)
    location = models.CharField(max_length=200)
    available_beds = models.PositiveIntegerField(default=0)
    emergency_facilities = models.TextField(blank=True)
    contact_number = models.CharField(max_length=30, blank=True)
    village = models.ForeignKey(
        Village, null=True, blank=True, on_delete=models.SET_NULL, related_name='hospitals'
    )

    def __str__(self):
        return self.hospital_name


class RescueTask(models.Model):
    disaster = models.ForeignKey(
        Disaster, null=True, blank=True, on_delete=models.SET_NULL, related_name='tasks'
    )
    village = models.ForeignKey(Village, on_delete=models.PROTECT, related_name='tasks')
    start_village = models.ForeignKey(
        Village, null=True, blank=True, on_delete=models.SET_NULL, related_name='+'
    )
    assigned_to = models.ForeignKey(
        settings.AUTH_USER_MODEL, null=True, blank=True, on_delete=models.SET_NULL,
        related_name='rescue_tasks',
    )
    resource = models.ForeignKey(
        Resource, null=True, blank=True, on_delete=models.SET_NULL, related_name='tasks'
    )
    resource_quantity = models.PositiveIntegerField(default=0)
    task_description = models.TextField()
    priority = models.CharField(max_length=20, default="Medium")
    status = models.CharField(max_length=30, choices=TASK_STATUSES, default="Pending")
    report = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        return f"{self.village} ({self.priority})"
