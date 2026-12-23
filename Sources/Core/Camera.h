#pragma once

using namespace DirectX;

// Camera class for 3D navigation
class Camera
{
public:
    Camera();
    ~Camera() = default;

    void Update(float deltaTime);
    void ProcessMouseMovement(float deltaX, float deltaY);
    void ProcessMouseWheel(float deltaWheel);
    void ProcessKeyboard(bool w, bool s, bool a, bool d);

    // Get view matrix
    DirectX::XMMATRIX GetViewMatrix() const;
    DirectX::XMFLOAT3 GetPosition() const { return m_Position; }
    DirectX::XMFLOAT3 GetLookDirection() const { return m_LookDirection; }
    float GetYaw() const { return m_Yaw; }
    float GetPitch() const { return m_Pitch; }
    float GetFovY() const { return m_FovY; }

    // Projection matrix
    void SetProjectionParameters(float fovY, float aspectRatio, float nearZ, float farZ);
    DirectX::XMMATRIX GetProjMatrix() const;
    DirectX::XMMATRIX GetInvViewMatrix() const;

    // Camera control state
    void SetCameraMode(bool active) { m_CameraModeActive = active; }
    bool IsCameraModeActive() const { return m_CameraModeActive; }

    float GetMoveSpeed() const { return m_MoveSpeed; }
    void SetMoveSpeed(float speed) { m_MoveSpeed = speed; }

private:
    // Camera position and orientation
    DirectX::XMFLOAT3 m_Position;
    float m_Yaw;      // Rotation around Y axis (left/right)
    float m_Pitch;    // Rotation around X axis (up/down)
    DirectX::XMFLOAT3 m_LookDirection;
    DirectX::XMFLOAT3 m_UpDirection;

    // Movement speeds
    float m_MoveSpeed;
    float m_RotationSpeed;
    float m_ZoomSpeed;

    // Camera mode state
    bool m_CameraModeActive;
    bool m_Keys[4]; // W, S, A, D

    // Projection parameters
    float m_FovY;
    float m_AspectRatio;
    float m_NearZ;
    float m_FarZ;

    // Update vectors based on current rotation
    DirectX::XMVECTOR GetForwardVector() const;
    DirectX::XMVECTOR GetRightVector() const;
};