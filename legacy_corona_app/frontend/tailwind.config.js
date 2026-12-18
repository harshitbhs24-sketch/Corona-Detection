/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        scientific: {
          50: '#f0f9ff',
          100: '#e0f2fe',
          500: '#0ea5e9', // Sky blue
          600: '#0284c7', // Medical Blue
          700: '#0369a1',
          900: '#0c4a6e',
          950: '#082f49',
        },
        dark: {
          900: '#0b0c15', // Deep space black
          800: '#151621', // Card bg
          700: '#1f202e',
        }
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', 'sans-serif'],
      }
    },
  },
  plugins: [],
}
