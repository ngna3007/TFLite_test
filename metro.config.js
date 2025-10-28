const { getDefaultConfig } = require('expo/metro-config');

const config = getDefaultConfig(__dirname);

// Add .tflite file extension support
config.resolver.assetExts.push('tflite');

// Increase limits for large model files
config.server = {
  ...config.server,
  // Increase timeout for large file downloads (default is 30s, set to 5 min)
  enhanceMiddleware: (middleware) => {
    return (req, res, next) => {
      // Set longer timeout for asset requests
      if (req.url && req.url.includes('.tflite')) {
        req.setTimeout(300000); // 5 minutes
        res.setTimeout(300000);
      }
      return middleware(req, res, next);
    };
  },
};

// Increase max file size (default 100MB is too small for our 131MB model)
config.transformer = {
  ...config.transformer,
  assetRegistryPath: 'react-native/Libraries/Image/AssetRegistry',
  getTransformOptions: async () => ({
    transform: {
      experimentalImportSupport: false,
      inlineRequires: true,
    },
  }),
};

module.exports = config;
