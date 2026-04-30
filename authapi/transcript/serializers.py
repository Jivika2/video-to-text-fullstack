from rest_framework import serializers
from .models import Transcription
from account.models import User  # your user model path

class UserSerializer(serializers.ModelSerializer):
    class Meta:
        model = User
        fields = ['id', 'email', 'name']

class TranscriptionSerializer(serializers.ModelSerializer):
    user = UserSerializer(read_only=True)

    class Meta:
        model = Transcription
        fields = ['id', 'user', 'video_file', 'transcript', 'created_at']
