import React, { useState } from 'react';
import {
  Box,
  Button,
  Typography,
  CircularProgress,
  TextField,
} from '@mui/material';

const VideoToTextPage = () => {
  const [selectedFile, setSelectedFile] = useState(null);
  const [convertedText, setConvertedText] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const handleFileChange = (event) => {
    const file = event.target.files[0];
    setSelectedFile(file);

    if (file) {
      setError(`Adding ${file.name}`);
    } else {
      setError('');
    }
  };

  const handleConvert = async () => {
    if (!selectedFile) {
      setError('Please select a file first.');
      return;
    }

    setLoading(true);
    setError('');
    setConvertedText('');

    const formData = new FormData();
    formData.append('video', selectedFile);

    try {
      const response = await fetch('http://localhost:8000/api/transcriptions/', {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        const contentType = response.headers.get('content-type');
        if (contentType && contentType.includes('application/json')) {
          const errorData = await response.json();
          throw new Error(errorData.error || 'Conversion failed');
        } else {
          const errorText = await response.text();
          throw new Error(
            errorText || 'Server error: Non-JSON response received.'
          );
        }
      }

      const data = await response.json();
      setConvertedText(data.transcript);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <Box sx={{ maxWidth: 600, margin: 'auto', paddingTop: 5 }}>
      <Typography variant="h4" gutterBottom align="center">
        Video to Text Converter
      </Typography>

      {/* File Input */}
      <Box sx={{ marginY: 2 }}>
        <input
          type="file"
          accept="video/*"
          onChange={handleFileChange}
          id="file-input"
          style={{ display: 'none' }}
        />
        <label htmlFor="file-input">
          <Button variant="outlined" component="span">
            Choose File
          </Button>
        </label>
      </Box>

      {/* Convert Button */}
      <Button
        variant="contained"
        onClick={handleConvert}
        disabled={loading}
        sx={{ marginY: 2 }}
      >
        {loading ? 'Converting...' : 'Convert'}
      </Button>

      {/* Loading Indicator */}
      {loading && <CircularProgress sx={{ marginY: 2 }} />}

      {/* Error Message */}
      {error && (
        <TextField
          error
          id="outlined-error-helper-text"
          label="Error"
          value={error}
          helperText="Unexpected error."
          fullWidth
          margin="normal"
          multiline
          rows={5}
        />
      )}

      {/* Converted Text */}
      {convertedText && (
        <Box sx={{ marginTop: 3 }}>
          <Typography variant="h6">Converted Text:</Typography>
          <TextField
            multiline
            rows={10}
            variant="outlined"
            fullWidth
            value={convertedText}
            InputProps={{
              readOnly: true,
            }}
          />
        </Box>
      )}
    </Box>
  );
};

export default VideoToTextPage;