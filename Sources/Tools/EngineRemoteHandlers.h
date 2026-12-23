#pragma once

#include "EngineCommandQueue.h"

class Application;

EngineResponse HandleEngineCommand(Application& app, const EngineJson::Request& request);
