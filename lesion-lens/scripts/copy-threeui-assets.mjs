#!/usr/bin/env node
/**
 * Copy ThreeUI runtime assets to public/ directory.
 * Some ThreeUI components fetch assets from root-relative URLs.
 */

import fs from 'fs';
import path from 'path';

const sourceDir = path.resolve('node_modules/@designcodeio/threeui/lib-dist/assets');
const destDir = path.resolve('frontend/public/threeui-assets');

if (!fs.existsSync(sourceDir)) {
    console.log('ThreeUI assets not found at', sourceDir);
    console.log('Run `npm install` in frontend/ first.');
    process.exit(0); // Don't fail build
}

fs.mkdirSync(destDir, { recursive: true });

function copyRecursive(src, dest) {
    const entries = fs.readdirSync(src, { withFileTypes: true });
    for (const entry of entries) {
        const srcPath = path.join(src, entry.name);
        const destPath = path.join(dest, entry.name);
        if (entry.isDirectory()) {
            fs.mkdirSync(destPath, { recursive: true });
            copyRecursive(srcPath, destPath);
        } else {
            fs.copyFileSync(srcPath, destPath);
        }
    }
}

copyRecursive(sourceDir, destDir);
console.log('Copied ThreeUI assets to', destDir);