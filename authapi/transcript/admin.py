from django.contrib import admin
from .models import Transcription

@admin.register(Transcription)
class TranscriptionAdmin(admin.ModelAdmin):
    list_display = ('id','user', 'video_file', 'short_transcript', 'created_at')
    search_fields = ('transcript',)
    list_filter = ('created_at',)
    readonly_fields = ('video_file', 'transcript', 'created_at')

    def short_transcript(self, obj):
        """Display a shortened version of the transcript in the list view."""
        return obj.transcript[:50] + "..." if len(obj.transcript) > 50 else obj.transcript

    short_transcript.short_description = "Transcript"
