using UnityEngine;
using UnityEngine.InputSystem;

[RequireComponent(typeof(Rigidbody))]
public class PlayerCubeMover : MonoBehaviour
{
    [Header("Movement")]
    public float walkSpeed = 5f;
    public float sprintSpeed = 9f;

    [Header("Stealth Noise Radius")]
    public float walkNoiseRadius = 2f;
    public float sprintNoiseRadius = 8f;

    [Header("Batman Pillar Perch (Space)")]
    public float grappleRange = 6f;
    public float perchSpeed = 18f;
    public float perchTopOffset = 0.05f;
    public LayerMask pillarMask;

    public float CurrentNoiseRadius { get; private set; }
    public bool IsPerchedOnPillar { get; private set; }

    private Rigidbody _rb;
    private Vector2 _moveInput;
    private bool _sprintHeld;
    private bool _isMovingToPerch;
    private Vector3 _perchTargetPos;
    private float _halfHeight = 0.5f;

    private void Awake()
    {
        _rb = GetComponent<Rigidbody>();
        _rb.constraints = RigidbodyConstraints.FreezeRotationX | RigidbodyConstraints.FreezeRotationZ;

        if (TryGetComponent<Collider>(out var col))
        {
            _halfHeight = col.bounds.extents.y;
        }
    }

    private void Update()
    {
        Keyboard kb = Keyboard.current;
        if (kb == null)
        {
            _moveInput = Vector2.zero;
            _sprintHeld = false;
            return;
        }

        if (kb.spaceKey.wasPressedThisFrame)
        {
            HandleSpacePress();
        }

        float x = 0f;
        float y = 0f;

        if (kb.aKey.isPressed || kb.leftArrowKey.isPressed) x -= 1f;
        if (kb.dKey.isPressed || kb.rightArrowKey.isPressed) x += 1f;
        if (kb.sKey.isPressed || kb.downArrowKey.isPressed) y -= 1f;
        if (kb.wKey.isPressed || kb.upArrowKey.isPressed) y += 1f;

        _moveInput = new Vector2(x, y);
        if (_moveInput.sqrMagnitude > 1f)
        {
            _moveInput.Normalize();
        }

        _sprintHeld = kb.leftShiftKey.isPressed;
    }

    private void HandleSpacePress()
    {
        
        if (IsPerchedOnPillar || _isMovingToPerch)
        {
            DropFromPerch();
            return;
        }

        Collider[] hits = Physics.OverlapSphere(transform.position, grappleRange, pillarMask);
        Collider best = null;
        float bestDist = float.MaxValue;

        foreach (Collider col in hits)
        {
            float d = Vector3.Distance(transform.position, col.ClosestPoint(transform.position));
            if (d < bestDist)
            {
                bestDist = d;
                best = col;
            }
        }

        if (best == null) return;

        Bounds b = best.bounds;
        float clampedX = Mathf.Clamp(transform.position.x, b.min.x + 0.25f, b.max.x - 0.25f);
        float clampedZ = Mathf.Clamp(transform.position.z, b.min.z + 0.25f, b.max.z - 0.25f);
        float topY = b.max.y + _halfHeight + perchTopOffset;

        _perchTargetPos = new Vector3(clampedX, topY, clampedZ);
        _isMovingToPerch = true;
        IsPerchedOnPillar = true;
        CurrentNoiseRadius = 0f;

        _rb.isKinematic = true;
    }

    private void DropFromPerch()
    {
        _isMovingToPerch = false;
        IsPerchedOnPillar = false;
        _rb.isKinematic = false;
    }

    private void FixedUpdate()
    {
        if (_isMovingToPerch)
        {
            Vector3 next = Vector3.MoveTowards(transform.position, _perchTargetPos, perchSpeed * Time.fixedDeltaTime);
            transform.position = next;

            if (Vector3.Distance(transform.position, _perchTargetPos) <= 0.03f)
            {
                transform.position = _perchTargetPos;
                _isMovingToPerch = false;
            }
            return;
        }

        if (IsPerchedOnPillar)
        {
            CurrentNoiseRadius = 0f;
            // Moving off the pillar top drops back down
            if (!_isMovingToPerch && _moveInput.sqrMagnitude > 0.01f)
            {
                DropFromPerch();
            }
            return;
        }

        Vector3 move = new Vector3(_moveInput.x, 0f, _moveInput.y);
        bool isMoving = move.sqrMagnitude > 0.01f;
        bool isSprinting = isMoving && _sprintHeld;

        float speed = isSprinting ? sprintSpeed : walkSpeed;
        _rb.MovePosition(_rb.position + move * speed * Time.fixedDeltaTime);

        if (!isMoving)
            CurrentNoiseRadius = 0f;
        else
            CurrentNoiseRadius = isSprinting ? sprintNoiseRadius : walkNoiseRadius;
    }

    private void OnDrawGizmosSelected()
    {
        Gizmos.color = Color.cyan;
        Gizmos.DrawWireSphere(transform.position, CurrentNoiseRadius);

        Gizmos.color = Color.green;
        Gizmos.DrawWireSphere(transform.position, grappleRange);
    }
}