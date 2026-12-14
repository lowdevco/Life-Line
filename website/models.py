from django.db import models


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

    def __str__(self):
        return self.village_name


class Resource(models.Model):
    resource_name = models.CharField(max_length=100)
    quantity = models.PositiveIntegerField(default=0)
    location = models.CharField(max_length=200)
    availability = models.CharField(max_length=50, default="Available")

    def __str__(self):
        return self.resource_name


class Disaster(models.Model):
    disaster_type = models.CharField(max_length=100)
    date = models.DateField()
    location = models.CharField(max_length=200)
    severity = models.CharField(max_length=50, default="Medium")
    description = models.TextField(blank=True)

    def __str__(self):
        return f"{self.disaster_type} - {self.location}"


class Hospital(models.Model):
    hospital_name = models.CharField(max_length=150)
    location = models.CharField(max_length=200)
    available_beds = models.PositiveIntegerField(default=0)
    emergency_facilities = models.TextField(blank=True)
    contact_number = models.CharField(max_length=30, blank=True)

    def __str__(self):
        return self.hospital_name


class RescueTask(models.Model):
    village_name = models.CharField(max_length=100)
    task_description = models.TextField()
    priority = models.CharField(max_length=20, default="Medium")
    assigned_team = models.CharField(max_length=50, default="rescue")
    status = models.CharField(max_length=30, default="Pending")
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.village_name} ({self.priority})"
