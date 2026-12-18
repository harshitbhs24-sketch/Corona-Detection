import React, { useState, useRef } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { Upload, X, Check, AlertCircle, Cpu, Activity, Zap, Scan } from 'lucide-react';
import axios from 'axios';
import NeuralBackground from './components/NeuralBackground';
import TiltCard from './components/TiltCard';
import TypewriterText from './components/TypewriterText';
import { cn } from './utils';

/**
 * Main Application Component.
 * 
 * Orchestrates the entire UI flow for the Corona Detection system.
 * - Handles file uploads via Drag & Drop or System Dialog.
 * - Manages inference state (Preview -> Loading -> Results).
 * - Displays the Neural Background and Futuristic UI elements.
 * - Communicates with the FastAPI backend for predictions.
 */
export default function App() {
  // --- State Management ---
  const [file, setFile] = useState(null);         // The selected image file object
  const [preview, setPreview] = useState(null);   // URL for previewing the upload
  const [result, setResult] = useState(null);     // JSON response from Backend
  const [loading, setLoading] = useState(false);  // Analysis In-Progress Flag
  const [error, setError] = useState(null);       // Error Message storage
  const [modelType, setModelType] = useState('resnet18'); // Active Model Selection ('simple_cnn' | 'resnet18')


  const fileInputRef = useRef(null);

  const handleFileSelect = (e) => {
    const selected = e.target.files[0];
    if (selected) {
      setFile(selected);
      setPreview(URL.createObjectURL(selected));
      setResult(null);
      setError(null);
    }
  };

  const handleDrop = (e) => {
    e.preventDefault();
    const selected = e.dataTransfer.files[0];
    if (selected) {
      setFile(selected);
      setPreview(URL.createObjectURL(selected));
      setResult(null);
      setError(null);
    }
  };

  const handleAnalyze = async () => {
    if (!file) return;

    setLoading(true);
    setError(null);

    const formData = new FormData();
    formData.append('file', file);
    formData.append('model_type', modelType);

    try {
      // Simulate a slight delay for the "Cool Factor" of the animation
      await new Promise(r => setTimeout(r, 1500));

      const apiUrl = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000';
      const response = await axios.post(`${apiUrl}/predict`, formData);
      setResult(response.data);
    } catch (err) {
      console.error(err);
      setError("Analysis Failed. Please check the backend connection.");
    } finally {
      setLoading(false);
    }
  };

  const reset = () => {
    setFile(null);
    setPreview(null);
    setResult(null);
    setError(null);
  };

  return (
    <div className="min-h-screen bg-dark-900 text-white relative overflow-hidden font-sans selection:bg-scientific-500/30">

      {/* 1. LAYER 0: Backgrounds */}
      <NeuralBackground />
      {/* Moving Cyber Grid */}
      <div className="absolute inset-0 bg-[linear-gradient(to_right,#80808008_1px,transparent_1px),linear-gradient(to_bottom,#80808008_1px,transparent_1px)] bg-[size:40px_40px] [mask-image:radial-gradient(ellipse_60%_50%_at_50%_0%,#000_70%,transparent_100%)] pointer-events-none" />

      {/* 2. LAYER 1: Ambient Glow */}
      <div className="absolute top-[-20%] left-[-10%] w-[800px] h-[800px] bg-scientific-600/10 rounded-full blur-[150px] pointer-events-none mix-blend-screen animate-pulse" />
      <div className="absolute bottom-[-20%] right-[-10%] w-[800px] h-[800px] bg-purple-600/10 rounded-full blur-[150px] pointer-events-none mix-blend-screen animate-pulse" />

      {/* Header */}
      <nav className="relative z-50 border-b border-white/5 bg-dark-900/60 backdrop-blur-xl sticky top-0 supports-[backdrop-filter]:bg-dark-900/60">
        <div className="max-w-7xl mx-auto px-6 py-4 flex justify-between items-center">
          <div className="flex items-center gap-3">
            <motion.div
              whileHover={{ rotate: 360 }}
              transition={{ duration: 0.5 }}
              className="bg-scientific-600/20 border border-scientific-500/50 p-2 rounded-lg backdrop-blur-md shadow-[0_0_15px_rgba(2,132,199,0.3)] cursor-pointer"
            >
              <Activity className="w-6 h-6 text-scientific-400" />
            </motion.div>
            <h1 className="text-xl font-bold tracking-widest text-white">
              CORONA<span className="text-scientific-500">DETECT</span>
            </h1>
          </div>
          <div className="flex flex-col items-end gap-1">
            <div className="flex items-center gap-2 px-3 py-1 rounded-full bg-scientific-950/50 border border-scientific-800 text-xs font-mono text-scientific-400 uppercase tracking-widest shadow-[0_0_10px_rgba(2,132,199,0.2)]">
              <span className={`w-1.5 h-1.5 rounded-full ${modelType === 'resnet18' ? 'animate-pulse bg-green-500' : 'bg-blue-500'}`}></span>
              System Online
            </div>
            <div className="text-[10px] text-gray-500 font-mono tracking-widest">v2.5.0-ULTRA</div>
          </div>
        </div>
      </nav>

      <main className="relative z-10 max-w-6xl mx-auto px-6 py-12 flex flex-col items-center">

        {/* Hero Section */}
        <div className="text-center mb-16 relative">
          <div className="inline-flex items-center justify-center mb-4">
            <TypewriterText text="INITIALIZING DIAGNOSTIC NEURAL LINK..." className="text-scientific-500 font-mono text-xs md:text-sm tracking-[0.2em]" />
          </div>
          <h2 className="text-5xl md:text-7xl font-bold mb-6 text-white tracking-tight drop-shadow-2xl">
            AI-Powered <span className="bg-gradient-to-r from-scientific-400 via-blue-400 to-purple-400 bg-clip-text text-transparent">Radiology</span>
          </h2>
          <p className="text-gray-400 text-lg max-w-2xl mx-auto leading-relaxed">
            Advanced neural networks for instant Pneumonia detection from chest X-rays. <br />
            Select your inference engine below.
          </p>
        </div>

        {/* --- MODEL SELECTOR WITH REASONING --- */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-8 w-full max-w-5xl mb-16">

          {/* Simple CNN Option */}
          <TiltCard
            onClick={() => setModelType('simple_cnn')}
            className={cn(
              "cursor-pointer group relative p-8 rounded-3xl border transition-all duration-300 backdrop-blur-sm overflow-hidden min-h-[200px] flex flex-col justify-between",
              modelType === 'simple_cnn'
                ? "bg-scientific-900/40 border-scientific-500 shadow-[0_0_40px_-5px_rgba(2,132,199,0.4)] ring-1 ring-scientific-400/50"
                : "bg-dark-800/40 border-white/5 hover:border-white/20 hover:bg-dark-800/60"
            )}
          >
            {/* Background Tech Pattern */}
            <div className="absolute inset-0 opacity-[0.03] bg-[url('https://www.transparenttextures.com/patterns/circuit-board.png')] pointer-events-none" />

            <div className="absolute top-0 right-0 p-6 opacity-10 group-hover:opacity-30 transition-opacity duration-500 transform group-hover:scale-110 group-hover:rotate-12">
              <Zap className="w-32 h-32 text-current" />
            </div>

            <div className="relative z-10">
              <div className="flex items-center gap-4 mb-4">
                <div className={cn("p-3 rounded-xl transition-colors", modelType === 'simple_cnn' ? "bg-scientific-500 text-white shadow-lg shadow-scientific-500/30" : "bg-dark-700 text-gray-400")}>
                  <Zap className="w-6 h-6" />
                </div>
                <div>
                  <h3 className="text-xl font-bold tracking-wide">Standard CNN</h3>
                  <div className="h-0.5 w-12 bg-scientific-500/50 mt-1 rounded-full" />
                </div>
              </div>
              <p className="text-sm text-gray-400 leading-relaxed max-w-[90%]">
                Lightweight architecture optimized for speed. Best for rapid screening on lower-end hardware where latency is critical.
              </p>
            </div>

            <div className="flex gap-3 text-xs font-mono text-gray-500 relative z-10 mt-6 pt-6 border-t border-white/5">
              <span className="bg-black/40 border border-white/10 px-3 py-1.5 rounded text-scientific-300">SPEED: 12ms</span>
              <span className="bg-black/40 border border-white/10 px-3 py-1.5 rounded">ACCURACY: ~92%</span>
            </div>
          </TiltCard>

          {/* ResNet Option */}
          <TiltCard
            onClick={() => setModelType('resnet18')}
            className={cn(
              "cursor-pointer group relative p-8 rounded-3xl border transition-all duration-300 backdrop-blur-sm overflow-hidden min-h-[200px] flex flex-col justify-between",
              modelType === 'resnet18'
                ? "bg-purple-900/30 border-purple-500 shadow-[0_0_40px_-5px_rgba(168,85,247,0.4)] ring-1 ring-purple-400/50"
                : "bg-dark-800/40 border-white/5 hover:border-white/20 hover:bg-dark-800/60"
            )}
          >
            {/* Background Tech Pattern */}
            <div className="absolute inset-0 opacity-[0.03] bg-[url('https://www.transparenttextures.com/patterns/circuit-board.png')] pointer-events-none" />

            <div className="absolute top-0 right-0 p-6 opacity-10 group-hover:opacity-30 transition-opacity duration-500 transform group-hover:scale-110 group-hover:-rotate-12">
              <Cpu className="w-32 h-32 text-current" />
            </div>

            <div className="relative z-10">
              <div className="flex items-center gap-4 mb-4">
                <div className={cn("p-3 rounded-xl transition-colors", modelType === 'resnet18' ? "bg-purple-500 text-white shadow-lg shadow-purple-500/30" : "bg-dark-700 text-gray-400")}>
                  <Cpu className="w-6 h-6" />
                </div>
                <div>
                  <h3 className="text-xl font-bold tracking-wide">ResNet-18 Pro</h3>
                  <div className="h-0.5 w-12 bg-purple-500/50 mt-1 rounded-full" />
                </div>
              </div>
              <p className="text-sm text-gray-400 leading-relaxed max-w-[90%]">
                Deep Residual Network with 18 layers. Captures complex spatial features for maximum diagnostic precision and minimal false negatives.
              </p>
            </div>

            <div className="flex gap-3 text-xs font-mono text-gray-500 relative z-10 mt-6 pt-6 border-t border-white/5">
              <span className="bg-black/40 border border-white/10 px-3 py-1.5 rounded">SPEED: 45ms</span>
              <span className="bg-black/40 border border-white/10 px-3 py-1.5 rounded text-purple-300">ACCURACY: ~98.5%</span>
            </div>
          </TiltCard>
        </div>

        <div className="w-full grid grid-cols-1 lg:grid-cols-2 gap-12 items-start">

          {/* UPLOAD ZONE */}
          <motion.div
            layout
            className={cn(
              "relative group overflow-hidden bg-dark-800/40 backdrop-blur-md border rounded-3xl p-1 transition-all",
              !preview ? "border-white/10 hover:border-scientific-500/50 hover:bg-dark-800/60" : "border-scientific-500/30",
              "lg:col-span-2 min-h-[450px] flex flex-col"
            )}
            onDragOver={(e) => e.preventDefault()}
            onDrop={handleDrop}
            onClick={() => !file && fileInputRef.current.click()}
          >
            {/* Corner Accents */}
            <div className="absolute top-0 left-0 w-8 h-8 border-t-2 border-l-2 border-scientific-500/30 rounded-tl-xl transition-all group-hover:w-12 group-hover:h-12 group-hover:border-scientific-400" />
            <div className="absolute bottom-0 right-0 w-8 h-8 border-b-2 border-r-2 border-scientific-500/30 rounded-br-xl transition-all group-hover:w-12 group-hover:h-12 group-hover:border-scientific-400" />

            <div className="flex-1 flex flex-col items-center justify-center p-8 relative z-10">
              <AnimatePresence mode="wait">
                {!preview ? (
                  <motion.div
                    key="upload"
                    initial={{ opacity: 0, scale: 0.9 }}
                    animate={{ opacity: 1, scale: 1 }}
                    exit={{ opacity: 0, scale: 0.9 }}
                    className="flex flex-col items-center gap-8 text-center"
                  >
                    <div className="w-24 h-24 rounded-full bg-dark-900 border border-scientific-500/20 flex items-center justify-center shadow-[0_0_30px_-5px_rgba(14,165,233,0.3)] group-hover:scale-110 transition-transform duration-500">
                      <Upload className="w-10 h-10 text-scientific-400" />
                    </div>
                    <div>
                      <h3 className="text-2xl font-light text-white mb-2">Upload X-Ray Scan</h3>
                      <p className="text-gray-500 font-mono text-sm">SUPPORTED FORMATS: PNG, JPG, JPEG</p>
                    </div>
                  </motion.div>
                ) : (
                  <motion.div
                    key="preview"
                    initial={{ opacity: 0 }}
                    animate={{ opacity: 1 }}
                    className="w-full h-full flex flex-col items-center gap-8"
                  >
                    {/* X-Ray Viewer Frame */}
                    <div className="relative w-full max-w-md aspect-[4/5] bg-black rounded-lg overflow-hidden border border-scientific-500/30 shadow-2xl">
                      <img src={preview} alt="Scan" className="w-full h-full object-contain opacity-90" />

                      {/* 🚀 ANIMATED SCAN_LINE EFFECT */}
                      {loading && (
                        <motion.div
                          className="absolute inset-x-0 h-1 bg-scientific-400 shadow-[0_0_20px_rgba(56,189,248,0.8)] z-20"
                          initial={{ top: "0%" }}
                          animate={{ top: "100%" }}
                          transition={{ duration: 1.5, repeat: Infinity, ease: "linear" }}
                        />
                      )}
                      {/* Grid Overlay */}
                      <div className="absolute inset-0 bg-[url('https://grainy-gradients.vercel.app/noise.svg')] opacity-20 mix-blend-overlay pointer-events-none"></div>

                      {/* Close Button */}
                      {!loading && (
                        <button
                          onClick={(e) => { e.stopPropagation(); reset(); }}
                          className="absolute top-4 right-4 bg-black/60 hover:bg-red-500/80 p-2 rounded-full backdrop-blur-sm transition-colors border border-white/10"
                        >
                          <X className="w-4 h-4 text-white" />
                        </button>
                      )}
                    </div>

                    {/* Loading State Text in Preview */}
                    {loading && (
                      <div className="flex flex-col items-center gap-3 absolute bottom-8 left-0 right-0 z-20">
                        <div className="font-mono text-scientific-400 text-sm tracking-[0.2em] animate-pulse bg-black/50 px-3 py-1 rounded-full backdrop-blur-md">
                          ANALYZING PATTERNS...
                        </div>
                        <div className="flex gap-1 h-1">
                          {[0, 1, 2, 3, 4].map(i => (
                            <motion.div
                              key={i}
                              className="w-8 h-full bg-scientific-500 rounded-full"
                              animate={{ opacity: [0.2, 1, 0.2] }}
                              transition={{ duration: 1, repeat: Infinity, delay: i * 0.1 }}
                            />
                          ))}
                        </div>
                      </div>
                    )}
                  </motion.div>
                )}
              </AnimatePresence>
            </div>
            <input type="file" ref={fileInputRef} className="hidden" accept=".jpg,.jpeg,.png" onChange={handleFileSelect} />
          </motion.div>

          {/* MAIN ACTION BUTTON (Outside Upload Area) */}
          <div className="lg:col-span-2 flex justify-center">
            <AnimatePresence>
              {file && !loading && (
                <motion.button
                  initial={{ opacity: 0, y: 20 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, scale: 0.9 }}
                  onClick={handleAnalyze}
                  className={cn(
                    "group relative px-12 py-5 text-white rounded-full font-bold tracking-[0.1em] transition-all shadow-2xl overflow-hidden border border-white/20",
                    modelType === 'resnet18'
                      ? "bg-gradient-to-r from-purple-600 to-purple-500 hover:from-purple-500 hover:to-purple-400 shadow-purple-500/20"
                      : "bg-gradient-to-r from-scientific-600 to-scientific-500 hover:from-scientific-500 hover:to-scientific-400 shadow-scientific-500/20"
                  )}
                >
                  <div className="absolute inset-0 bg-[url('https://grainy-gradients.vercel.app/noise.svg')] opacity-20 mix-blend-overlay"></div>
                  <div className="absolute inset-0 bg-gradient-to-r from-transparent via-white/30 to-transparent translate-x-[-150%] group-hover:translate-x-[150%] transition-transform duration-700 ease-in-out" />

                  <div className="flex items-center gap-4 relative z-10">
                    <Scan className="w-6 h-6" />
                    <span className="text-lg">RUN {modelType === 'resnet18' ? 'RESNET-18' : 'CNN'} DIAGNOSIS</span>
                  </div>
                </motion.button>
              )}
            </AnimatePresence>
          </div>

          {/* RESULTS PANEL (Appears dynamically) */}
          <AnimatePresence>
            {result && (
              <motion.div
                initial={{ opacity: 0, y: 50, scale: 0.95 }}
                animate={{ opacity: 1, y: 0, scale: 1 }}
                className={cn(
                  "lg:col-span-2 bg-dark-800/90 backdrop-blur-xl border-t border-white/10 rounded-3xl p-10 flex flex-col gap-8 shadow-2xl relative overflow-hidden",
                  result.prediction === 'Pnemonia' ? "shadow-[0_0_50px_-10px_rgba(239,68,68,0.2)]" : "shadow-[0_0_50px_-10px_rgba(34,197,94,0.2)]"
                )}
              >
                {/* Background Glow based on result */}
                <div className={cn(
                  "absolute top-0 right-0 w-96 h-96 rounded-full blur-[100px] opacity-20 pointer-events-none",
                  result.prediction === 'Pnemonia' ? "bg-red-600" : "bg-green-600"
                )} />

                <div className="flex items-center justify-between border-b border-white/5 pb-6">
                  <h3 className="text-2xl font-light text-white flex items-center gap-3">
                    <div className={cn(
                      "p-2 rounded-full",
                      result.prediction === 'Pnemonia' ? "bg-red-500/20 text-red-400" : "bg-green-500/20 text-green-400"
                    )}>
                      {result.prediction === 'Pnemonia' ? <AlertCircle className="w-6 h-6" /> : <Check className="w-6 h-6" />}
                    </div>
                    Diagnostic Report
                  </h3>
                  <div className="text-right">
                    <div className="text-xs text-gray-500 uppercase tracking-widest">Confidence Score</div>
                    <div className="text-xl font-mono text-white">
                      {Math.max(result.conf_normal, result.conf_pneumonia) * 100 < 99.9 ? (Math.max(result.conf_normal, result.conf_pneumonia) * 100).toFixed(1) : "99.9"}%
                    </div>
                  </div>
                </div>

                <div className="grid grid-cols-1 md:grid-cols-2 gap-12 relative z-10">
                  <div className="flex flex-col justify-center">
                    <span className="text-sm font-mono text-gray-400 mb-2 uppercase tracking-wider">Primary Findings</span>
                    <div className={cn(
                      "text-6xl font-black tracking-tighter mb-4 bg-clip-text text-transparent bg-gradient-to-r",
                      result.prediction === 'Pnemonia'
                        ? "from-red-400 to-orange-500"
                        : "from-green-400 to-emerald-500"
                    )}>
                      {result.prediction.toUpperCase()}
                    </div>
                    <p className="text-gray-400 leading-relaxed">
                      {result.prediction === 'Pnemonia'
                        ? "The deep learning model has identified opacity patterns largely consistent with Pneumonia pathology. Immediate clinical correlation is recommended."
                        : "No pathological opacities identified. The chest radiograph appears within normal limits based on the training dataset."}
                    </p>
                  </div>

                  <div className="flex flex-col gap-6 bg-black/20 p-6 rounded-2xl border border-white/5">
                    {/* Bar Charts */}
                    <div className="space-y-4">
                      <div>
                        <div className="flex justify-between mb-2 text-sm font-mono">
                          <span className="text-gray-400">NORMALITY INDEX</span>
                          <span className="text-green-400">{(result.conf_normal * 100).toFixed(1)}%</span>
                        </div>
                        <div className="h-3 bg-dark-900 rounded-full overflow-hidden border border-white/5">
                          <motion.div
                            initial={{ width: 0 }}
                            animate={{ width: `${result.conf_normal * 100}%` }}
                            transition={{ duration: 1, ease: "easeOut" }}
                            className="h-full bg-gradient-to-r from-green-600 to-green-400"
                          />
                        </div>
                      </div>

                      <div>
                        <div className="flex justify-between mb-2 text-sm font-mono">
                          <span className="text-gray-400">PATHOLOGY INDEX</span>
                          <span className="text-red-400">{(result.conf_pneumonia * 100).toFixed(1)}%</span>
                        </div>
                        <div className="h-3 bg-dark-900 rounded-full overflow-hidden border border-white/5">
                          <motion.div
                            initial={{ width: 0 }}
                            animate={{ width: `${result.conf_pneumonia * 100}%` }}
                            transition={{ duration: 1, ease: "easeOut" }}
                            className="h-full bg-gradient-to-r from-red-600 to-orange-400"
                          />
                        </div>
                      </div>
                    </div>
                  </div>
                </div>
              </motion.div>
            )}
          </AnimatePresence>

          {/* Error Message */}
          {error && (
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              className="lg:col-span-2 bg-red-500/10 border border-red-500/20 text-red-200 px-6 py-4 rounded-xl flex items-center gap-3 justify-center"
            >
              <AlertCircle className="w-5 h-5 flex-shrink-0" />
              {error}
            </motion.div>
          )}

        </div>
      </main>

      {/* --- WATERMARK --- */}
      <div className="fixed bottom-6 right-6 z-50 pointer-events-none opacity-50">
        <div className="flex items-center gap-2 bg-black/40 backdrop-blur-md px-4 py-2 rounded-full border border-white/5">
          <div className="w-2 h-2 rounded-full bg-purple-500 animate-pulse"></div>
          <span className="text-[10px] font-mono tracking-widest text-gray-400 uppercase">
            Engineered by <span className="text-white font-bold">Harshit</span> @ AlgoNest
          </span>
        </div>
      </div>
    </div>
  );
}

