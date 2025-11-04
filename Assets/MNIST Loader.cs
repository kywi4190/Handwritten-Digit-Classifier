using System;
using UnityEngine;

public class MNISTLoader : MonoBehaviour
{
    public TextAsset csvFile; // Drag your CSV file here in the inspector

    public (float[][], float[][]) LoadMNISTData(int numSamples)
    {
        // Make sure the CSV file is assigned in the inspector
        if (csvFile == null)
        {
            Debug.LogError("CSV file is not assigned!");
            return (null, null);
        }

        // Read the CSV content
        string[] dataLines = csvFile.text.Split(new char[] { '\n', '\r' }, StringSplitOptions.RemoveEmptyEntries);
        
        // Initialize the input and target arrays based on the number of samples and pixel values
        // Skip the first line (header)
        int dataLength = Mathf.Min(numSamples, dataLines.Length - 1); // Adjust length to skip the header
        float[][] inputs = new float[dataLength][];
        float[][] targets = new float[dataLength][];

        for (int i = 0; i < dataLength; i++)
        {
            // Split the line by comma to get each value
            string[] values = dataLines[i + 1].Split(','); // Start from the second line

            // Initialize the input array (784 pixel values)
            inputs[i] = new float[784];
            for (int j = 0; j < 784; j++)
            {
                // Normalize pixel values to [0, 1]
                inputs[i][j] = float.Parse(values[j + 1]) / 255.0f;
            }

            // Initialize the target array (one-hot encoding for digit classes 0-9)
            targets[i] = new float[10];
            int label = int.Parse(values[0]); // The first value is the label
            targets[i][label] = 1.0f;
        }

        return (inputs, targets);
    }
}
