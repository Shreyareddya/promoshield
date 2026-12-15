import React, { createContext, useContext, useEffect, useState } from 'react';

export type ThemeId = 'midnight-teal' | 'ink-navy' | 'smokey-gray';

export interface ThemePalette {
  id: ThemeId;
  name: string;
  shortName: string;
  description: string;
  swatches: [string, string, string];
  chartGrid: string;
  chartAxis: string;
  chartTooltipBg: string;
  chartTooltipBorder: string;
  chartTooltipText: string;
  barPrimary: string;
  shapPositive: string;
  shapNegative: string;
  cyFraud: string;
  cyNormal: string;
  cyEdge: string;
  cySelectedBorder: string;
}

export const THEMES: Record<ThemeId, ThemePalette> = {
  'midnight-teal': {
    id: 'midnight-teal',
    name: 'Soft Pearl, Midnight Teal & Sunset Peach',
    shortName: 'Soft Pearl',
    description: 'Soft Pearl Background with Deep Midnight Teal & Warm Sunset Peach',
    swatches: ['#f4efe6', '#093640', '#ff8f5e'],
    chartGrid: '#dfd5c5',
    chartAxis: '#093640',
    chartTooltipBg: '#fbf8f2',
    chartTooltipBorder: '#c8baa5',
    chartTooltipText: '#093640',
    barPrimary: '#ff8f5e',
    shapPositive: '#d66033',
    shapNegative: '#0c5463',
    cyFraud: '#cf4036',
    cyNormal: '#0c5463',
    cyEdge: '#8da6ab',
    cySelectedBorder: '#ff8f5e',
  },
  'ink-navy': {
    id: 'ink-navy',
    name: 'Ink Navy & Neon Pink',
    shortName: 'Ink Navy',
    description: 'Ink Navy & Pearl White with Pale Lavender & Neon Pink',
    swatches: ['#0e183b', '#d4c5ff', '#ff2e93'],
    chartGrid: '#2b3e87',
    chartAxis: '#d4c5ff',
    chartTooltipBg: '#0e183b',
    chartTooltipBorder: '#3d54a8',
    chartTooltipText: '#fafaff',
    barPrimary: '#d4c5ff',
    shapPositive: '#ff2e93',
    shapNegative: '#d4c5ff',
    cyFraud: '#ff2e93',
    cyNormal: '#d4c5ff',
    cyEdge: '#5c6fb8',
    cySelectedBorder: '#ff85c0',
  },
  'smokey-gray': {
    id: 'smokey-gray',
    name: 'Smokey Gray, Powder Blue & Sunset Peach',
    shortName: 'Smokey Gray',
    description: 'Smokey Gray & Powder Blue with Warm Sunset Peach',
    swatches: ['#2f343d', '#a7c7e7', '#ffa37a'],
    chartGrid: '#555f70',
    chartAxis: '#dce8f5',
    chartTooltipBg: '#2f343d',
    chartTooltipBorder: '#6b768b',
    chartTooltipText: '#f5f7fa',
    barPrimary: '#a7c7e7',
    shapPositive: '#ffa37a',
    shapNegative: '#a7c7e7',
    cyFraud: '#ffa37a',
    cyNormal: '#a7c7e7',
    cyEdge: '#7d889d',
    cySelectedBorder: '#f5f7fa',
  },
};

const STORAGE_KEY = 'promoshield-dashboard-theme';

interface ThemeContextValue {
  theme: ThemeId;
  setTheme: (next: ThemeId) => void;
  palette: ThemePalette;
}

const ThemeContext = createContext<ThemeContextValue | undefined>(undefined);

function getInitialTheme(): ThemeId {
  try {
    const saved = window.localStorage.getItem(STORAGE_KEY);
    if (saved === 'midnight-teal' || saved === 'ink-navy' || saved === 'smokey-gray') {
      return saved;
    }
  } catch {
    // Ignore storage access errors
  }
  return 'midnight-teal';
}

export const ThemeProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [theme, setThemeState] = useState<ThemeId>(getInitialTheme);

  const setTheme = (next: ThemeId) => {
    setThemeState(next);
    try {
      window.localStorage.setItem(STORAGE_KEY, next);
    } catch {
      // Ignore storage access errors
    }
  };

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
  }, [theme]);

  return (
    <ThemeContext.Provider value={{ theme, setTheme, palette: THEMES[theme] }}>
      {children}
    </ThemeContext.Provider>
  );
};

export function useTheme(): ThemeContextValue {
  const ctx = useContext(ThemeContext);
  if (!ctx) {
    throw new Error('useTheme must be used within a ThemeProvider');
  }
  return ctx;
}
