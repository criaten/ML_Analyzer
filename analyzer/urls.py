# urls.py
# analyzer/urls.py
from django.urls import path
from . import views

urlpatterns = [
    path('analyze/', views.analyze_dataset, name='analyze'),
    path('report/', views.generate_report, name='report'),
    path('chat/',         views.chat,            name='chat'),        # ← جديد
    path('execute/',      views.execute_code,    name='execute'),    # ← جديد   
]