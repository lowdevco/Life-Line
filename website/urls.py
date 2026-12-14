from django.urls import path
from . import views

urlpatterns = [
    path('', views.index, name='index'),
    path('login/', views.user_login, name='login'),
    path('rescue-login/', views.user_login, name='rescue_login'),
    path('logout/', views.user_logout, name='logout'),
    path('rescue-logout/', views.user_logout, name='rescue_logout'),
    path('register/', views.signup, name='register'),
    path('signup/', views.signup, name='signup'),

    path('dashboard/', views.dashboard, name='dashboard'),
    path('disaster/', views.disaster, name='disaster'),
    path('village/', views.village, name='village'),
    path('villages/', views.villages, name='villages'),
    path('edit-village/<int:village_id>/', views.edit_village, name='edit_village'),
    path('hospital/', views.hospital, name='hospital'),
    path('resource/', views.resource, name='resource'),
    path('resources/', views.resources, name='resources'),
    path('edit-resource/<int:resource_id>/', views.edit_resource, name='edit_resource'),
    path('delete-resource/<int:resource_id>/', views.delete_resource, name='delete_resource'),
    path('assign-task/', views.assign_task, name='assign_task'),
    path('success/', views.success, name='success'),
    path('village-success/', views.village_success, name='village_success'),

    path('rescue-dashboard/', views.rescue_dashboard, name='rescue_dashboard'),
    path('rescue-disasters/', views.rescue_disasters, name='rescue_disasters'),
    path('rescue-villages/', views.rescue_villages, name='rescue_villages'),
    path('rescue-tasks/', views.rescue_tasks, name='rescue_tasks'),

    path('damage-prediction/', views.damage_prediction, name='damage_prediction'),
    path('road-accessibility/', views.road_accessibility, name='road_accessibility'),
    path('village-priority/', views.village_priority, name='village_priority'),
    path('route-optimization/', views.route_optimization, name='route_optimization'),
]
