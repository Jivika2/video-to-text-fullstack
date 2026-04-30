from django.urls import path
from .views import TranscriptionListCreateView, TranscriptionView

urlpatterns = [
    path('transcriptions/', TranscriptionListCreateView.as_view(), name='transcription-list-create'),
    path('transcriptions/process/', TranscriptionView.as_view(), name='transcribe'),
]
