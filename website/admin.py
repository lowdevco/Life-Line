from django.contrib import admin
from .models import Disaster, Hospital, RescueTask, Resource, Road, Village

admin.site.register(Village)
admin.site.register(Resource)
admin.site.register(Disaster)
admin.site.register(Hospital)
admin.site.register(RescueTask)
admin.site.register(Road)
