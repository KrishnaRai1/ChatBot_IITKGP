import { useState, useEffect } from 'react';
import { BrowserRouter as Router, Routes, Route} from 'react-router-dom';
import Navbar from './components/Navbar/Navbar';
import Home from './pages/Home';
import About from './pages/About';
import AcademicUnits from './pages/AcademicUnits';
import Information from './pages/Information';
import Programs from './pages/Programs';
import Documents from './pages/Documents';
import News from './pages/News';
import FAQ from './pages/FAQ';
import Contact from './pages/Contact';
import Chatbot from './components/Chatbot/Chatbot';
import Footer from './components/Footer/Footer';
import ScrollToTop from './components/ScrollToTop/ScrollToTop';

function App() {
  const [theme, setTheme] = useState('dark');

  // Toggle theme on html element for proper CSS var application
  useEffect(() => {
    document.documentElement.className = `${theme}-theme`;
  }, [theme]);

  const toggleTheme = () => {
    setTheme(prev => (prev === 'dark' ? 'light' : 'dark'));
  };

  return (
    <Router>
      <ScrollToTop />
      <div className="page-layout">
        <Navbar toggleTheme={toggleTheme} theme={theme} />
        <Routes>
          <Route path="/" element={<Home />} />
          <Route path="/about" element={<About />} />
          <Route path="/academic-units" element={<AcademicUnits />} />
          <Route path="/information" element={<Information />} />
          <Route path="/programs" element={<Programs />} />
          <Route path="/documents" element={<Documents />} />
          <Route path="/news" element={<News />} />
          <Route path="/faq" element={<FAQ />} />
          <Route path="/contact" element={<Contact />} />
        </Routes>
        <Chatbot />
        <Footer />
      </div>
    </Router>
  );
}

export default App;
