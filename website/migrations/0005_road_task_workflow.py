import django.db.models.deletion
from django.conf import settings
from django.db import migrations, models


def link_records(apps, schema_editor):
    Village = apps.get_model('website', 'Village')
    Resource = apps.get_model('website', 'Resource')
    Hospital = apps.get_model('website', 'Hospital')
    RescueTask = apps.get_model('website', 'RescueTask')

    def find(name):
        return Village.objects.filter(village_name__iexact=(name or '').strip()).first()

    for model in (Resource, Hospital):
        for obj in model.objects.all():
            obj.village = find(obj.location)
            obj.save(update_fields=['village'])

    for task in RescueTask.objects.all():
        task.village = find(task.village_name) or Village.objects.create(village_name=task.village_name)
        task.save(update_fields=['village'])


class Migration(migrations.Migration):

    dependencies = [
        ('website', '0004_disaster_damage_prediction'),
        migrations.swappable_dependency(settings.AUTH_USER_MODEL),
    ]

    operations = [
        migrations.AddField(
            model_name='village',
            name='disaster',
            field=models.ForeignKey(blank=True, null=True, on_delete=django.db.models.deletion.SET_NULL, related_name='villages', to='website.disaster'),
        ),
        migrations.CreateModel(
            name='Road',
            fields=[
                ('id', models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name='ID')),
                ('distance_km', models.FloatField()),
                ('condition', models.CharField(choices=[('Open', 'Open'), ('Restricted', 'Restricted'), ('Blocked', 'Blocked')], default='Open', max_length=20)),
                ('from_village', models.ForeignKey(on_delete=django.db.models.deletion.CASCADE, related_name='roads_out', to='website.village')),
                ('to_village', models.ForeignKey(on_delete=django.db.models.deletion.CASCADE, related_name='roads_in', to='website.village')),
            ],
            options={
                'constraints': [models.UniqueConstraint(fields=('from_village', 'to_village'), name='unique_road')],
            },
        ),
        migrations.AddField(
            model_name='resource',
            name='village',
            field=models.ForeignKey(blank=True, null=True, on_delete=django.db.models.deletion.SET_NULL, related_name='resources', to='website.village'),
        ),
        migrations.AddField(
            model_name='hospital',
            name='village',
            field=models.ForeignKey(blank=True, null=True, on_delete=django.db.models.deletion.SET_NULL, related_name='hospitals', to='website.village'),
        ),
        migrations.AddField(
            model_name='rescuetask',
            name='village',
            field=models.ForeignKey(null=True, on_delete=django.db.models.deletion.PROTECT, related_name='tasks', to='website.village'),
        ),
        migrations.AddField(
            model_name='rescuetask',
            name='disaster',
            field=models.ForeignKey(blank=True, null=True, on_delete=django.db.models.deletion.SET_NULL, related_name='tasks', to='website.disaster'),
        ),
        migrations.AddField(
            model_name='rescuetask',
            name='start_village',
            field=models.ForeignKey(blank=True, null=True, on_delete=django.db.models.deletion.SET_NULL, related_name='+', to='website.village'),
        ),
        migrations.AddField(
            model_name='rescuetask',
            name='assigned_to',
            field=models.ForeignKey(blank=True, null=True, on_delete=django.db.models.deletion.SET_NULL, related_name='rescue_tasks', to=settings.AUTH_USER_MODEL),
        ),
        migrations.AddField(
            model_name='rescuetask',
            name='resource',
            field=models.ForeignKey(blank=True, null=True, on_delete=django.db.models.deletion.SET_NULL, related_name='tasks', to='website.resource'),
        ),
        migrations.AddField(
            model_name='rescuetask',
            name='resource_quantity',
            field=models.PositiveIntegerField(default=0),
        ),
        migrations.AddField(
            model_name='rescuetask',
            name='report',
            field=models.TextField(blank=True),
        ),
        migrations.AddField(
            model_name='rescuetask',
            name='updated_at',
            field=models.DateTimeField(auto_now=True),
        ),
        migrations.AlterField(
            model_name='rescuetask',
            name='status',
            field=models.CharField(choices=[('Pending', 'Pending'), ('In Progress', 'In Progress'), ('Completed', 'Completed')], default='Pending', max_length=30),
        ),
        migrations.RunPython(link_records, migrations.RunPython.noop),
        migrations.RemoveField(model_name='rescuetask', name='village_name'),
        migrations.RemoveField(model_name='rescuetask', name='assigned_team'),
        migrations.AlterField(
            model_name='rescuetask',
            name='village',
            field=models.ForeignKey(on_delete=django.db.models.deletion.PROTECT, related_name='tasks', to='website.village'),
        ),
    ]
