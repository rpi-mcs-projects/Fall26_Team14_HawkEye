% Use the authors MATLAB functions to simulate one car at a fixed pose
root = fileparts(fileparts(mfilename('fullpath')));
source = fullfile(root,'HawkEye-Data-Code','Synthesizer');
addpath(fullfile(source,'scripts'),fullfile(source,'scripts','functions'));
out = fullfile(root,'results');

% the seed keeps the reflector sampling and noise repeatable
rng(4560,'twister');
diary(fullfile(out,'synthesis_log.txt'));
timer = tic;
S = load(fullfile(source,'CAD','CAD_model_1.mat'));
points = S.cart_v / 1000;
angleDegrees = 30;
a = deg2rad(angleDegrees);
points(:,1:2) = points(:,1:2)*[cos(a),-sin(a);sin(a),cos(a)];
points = points + [0,7,-1.25];
% rotate the box with the car so the corners stay in the order the simulator expects
originalLimits = [min(S.cart_v);max(S.cart_v)]/1000;
[bx,by,bz] = meshgrid(originalLimits(:,1),originalLimits(:,2),originalLimits(:,3));
bbox = [bx(:),by(:),bz(:)];
bbox(:,1:2) = bbox(:,1:2)*[cos(a),-sin(a);sin(a),cos(a)];
bbox = bbox+[0,7,-1.25];
scene = struct('cart_v',points,'N_pt',size(points,1),'bbox',bbox);
visible = remove_occlusion(scene);
reflectors = model_point_reflector(visible,bbox);
assert(~isempty(reflectors),'No reflectors generated.');
fprintf('CAD points: %d; visible points: %d; reflectors: %d\n',size(points,1),size(visible,1),size(reflectors,1));
signal = simulate_radar_signal(reflectors);
heatmap = radar_dsp(signal);
assert(isequal(size(heatmap),[96,64,32]));
assert(all(isfinite(heatmap(:))) && all(heatmap(:)>=0));
elapsedSeconds = toc(timer);
fprintf('Heatmap: %s; finite and nonnegative; runtime %.2f s\n',mat2str(size(heatmap)),elapsedSeconds);
save(fullfile(out,'synthetic_scene.mat'),'points','visible','reflectors','heatmap','bbox','angleDegrees','elapsedSeconds','-v7');
f = figure('Visible','off','Position',[0 0 1100 350]);
tiledlayout(1,3,'TileSpacing','compact');
nexttile;
scatter3(visible(:,1),visible(:,2),visible(:,3),2,'.');
axis equal; view(35,20); xlabel('x (m)'); ylabel('y (m)'); zlabel('z (m)'); title('Visible CAD surface');
nexttile;
imagesc(linspace(58,121,64),3:0.125:14.875,10*log10(max(max(heatmap,[],3),eps)/max(heatmap(:))));
axis xy; clim([-40 0]); xlabel('Azimuth (degrees)'); ylabel('Range (m)'); title('Synthesized top view (dB)'); colorbar;
nexttile;
imagesc(linspace(58,121,64),linspace(76,107,32),10*log10(max(squeeze(max(heatmap,[],1)).',eps)/max(heatmap(:))));
clim([-40 0]); xlabel('Azimuth (degrees)'); ylabel('Polar angle (degrees)'); title('Synthesized front view (dB)'); colorbar;
exportgraphics(f,fullfile(out,'synthesis.png'),'Resolution',180); close(f);
diary off;
