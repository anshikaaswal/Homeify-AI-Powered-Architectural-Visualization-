import {type RouteConfig, index, route} from "@react-router/dev/routes";

export default [
    index("routes/home.tsx"),
    route('login', './routes/login.tsx'),
    route('signup', './routes/signup.tsx'),
    route('visualizer/:id', './routes/visualizer.$id.tsx'),
    route('api/generate', 'routes/api.generate.ts'),
    route('api/generate/:jobId', 'routes/api.generation.$jobId.ts'),
    route('api/models/:fileName', 'routes/api.models.$fileName.ts'),
    route('api/projects/:id', 'routes/api.projects.$id.ts'),
] satisfies RouteConfig;
